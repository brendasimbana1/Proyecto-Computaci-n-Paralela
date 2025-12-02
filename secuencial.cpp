#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>
#include <chrono> 

#include <libpq-fe.h>        // Conexión con PostgreSQL
#include <sys/types.h>
#include <sys/socket.h>      // Sockets TCP
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstdlib>
#include <cerrno>

using namespace std;

// Parámetros de conexión y servidor
#define DB_HOST "10.0.20.20"
#define DB_USER "servidor"
#define DB_PASS "1234"
#define DB_NAME "datasets"
#define PORT    8080

typedef vector<double> Point; // Representa un punto del dataset

// Estructuras para comunicación con el cliente
struct KMeansRequest {
    int k;
    int max_iters;
    int mode;       // no utilizado
};

struct ResponseHeader {
    double cpu_time;
    int    iterations;
    int    k;
    int    dim;
};

// Función auxiliar: distancia euclidiana al cuadrado
double distancia_sq(const Point& p1, const Point& p2) {
    double sum = 0.0;
    for (size_t i = 0; i < p1.size(); ++i) {
        double diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    return sum;
}

// Cargar el dataset completo desde PostgreSQL
vector<Point> cargar_dataset(int& dim) {
    vector<Point> datos;

    string conninfo = "host=" + string(DB_HOST) +
                      " user=" + string(DB_USER) +
                      " password=" + string(DB_PASS) +
                      " dbname=" + string(DB_NAME);

    PGconn* conn = PQconnectdb(conninfo.c_str());

    if (PQstatus(conn) != CONNECTION_OK) {
        cerr << "[ERROR DB] Fallo la conexión: " << PQerrorMessage(conn) << endl;
        PQfinish(conn);
        return datos;
    }

    PGresult* res = PQexec(conn, "SELECT v1, v2, v3, v4, v5 FROM dataset1;"); // Consulta fija de 5 dimensiones

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        cerr << "[ERROR DB] Query falló: " << PQerrorMessage(conn) << endl;
        PQclear(res);
        PQfinish(conn);
        return datos;
    }

    int filas = PQntuples(res);
    dim = PQnfields(res);

    // Convertir cada fila en un punto
    for (int i = 0; i < filas; i++) {
        Point p;
        for (int j = 0; j < dim; j++) {
            p.push_back(std::stod(PQgetvalue(res, i, j)));
        }
        datos.push_back(p);
    }

    PQclear(res);
    PQfinish(conn);
    return datos;
}

// Implementación secuencial del algoritmo K-means
void ejecutar_kmeans_secuencial(int K, int max_iters, int socket_cliente) {
    int dim = 0;
    vector<Point> puntos = cargar_dataset(dim); // Cargar dataset

    if (puntos.empty() || dim == 0) {
        cerr << "[ERROR] Dataset vacío." << endl;
        return;
    }

    size_t num_puntos = puntos.size();

    vector<Point> centroides(K);              // Centroides iniciales
    for (int i = 0; i < K; ++i)
        centroides[i] = puntos[i];           // Inicialización simple

    vector<int> asignaciones(num_puntos, -1); // Cluster asignado a cada punto
    vector<int> conteos_final(K, 0);          // Tamaños finales de los clusters

    auto start = std::chrono::high_resolution_clock::now();

    int iter_real = 0;

    // Iteraciones del algoritmo
    for (int iter = 0; iter < max_iters; ++iter) {
        bool hubo_cambios = false;

        // Fase de asignación: encontrar el centro más cercano
        for (size_t i = 0; i < num_puntos; ++i) {
            double min_dist = numeric_limits<double>::max();
            int mejor_cluster = -1;

            for (int j = 0; j < K; ++j) {
                double dist = distancia_sq(puntos[i], centroides[j]);
                if (dist < min_dist) {
                    min_dist = dist;
                    mejor_cluster = j;
                }
            }

            if (asignaciones[i] != mejor_cluster) {
                asignaciones[i] = mejor_cluster;
                hubo_cambios = true;
            }
        }

        // Fase de actualización: recomputar centroides
        vector<Point> nuevas_sumas(K, Point(dim, 0.0));
        vector<int> conteos(K, 0);

        for (size_t i = 0; i < num_puntos; ++i) {
            int id = asignaciones[i];
            conteos[id]++;
            for (int d = 0; d < dim; ++d)
                nuevas_sumas[id][d] += puntos[i][d];
        }

        for (int j = 0; j < K; ++j)
            if (conteos[j] > 0)
                for (int d = 0; d < dim; ++d)
                    centroides[j][d] = nuevas_sumas[j][d] / conteos[j];

        conteos_final = conteos;
        iter_real = iter + 1;

        if (!hubo_cambios) break; // Criterio de convergencia
    }

    auto end = std::chrono::high_resolution_clock::now();
    double tiempo_total = chrono::duration<double>(end - start).count();

    // Construir la respuesta para el cliente
    ResponseHeader header;
    header.cpu_time   = tiempo_total;
    header.iterations = iter_real;
    header.k          = K;
    header.dim        = dim;

    // Enviar resultados
    send(socket_cliente, &header, sizeof(header), 0);
    send(socket_cliente, conteos_final.data(), K * sizeof(int), 0);
}

// Servidor principal: recibe solicitudes y ejecuta K-means
int main() {
    int server_fd, new_socket;
    struct sockaddr_in address;
    int opt = 1;
    socklen_t addrlen = sizeof(address);

    server_fd = socket(AF_INET, SOCK_STREAM, 0); // Crear socket servidor

    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt, sizeof(opt));

    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port        = htons(PORT);

    bind(server_fd, (struct sockaddr*)&address, sizeof(address)); // Asociar puerto
    listen(server_fd, 5);                                         // Escuchar conexiones

    cout << "Servidor K-Means (SECUENCIAL) en puerto " << PORT << endl;

    // Atender múltiples clientes en bucle
    while (true) {
        new_socket = accept(server_fd, (struct sockaddr*)&address, &addrlen);

        KMeansRequest req;                  // Recibir configuración
        read(new_socket, &req, sizeof(req));

        ejecutar_kmeans_secuencial(req.k, req.max_iters, new_socket); // Ejecutar algoritmo

        close(new_socket); // Cerrar conexión con cliente
    }

    close(server_fd);
    return 0;
}
