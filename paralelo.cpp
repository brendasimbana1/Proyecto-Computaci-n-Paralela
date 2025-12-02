#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>

#include <omp.h>            // Biblioteca para paralelismo con OpenMP
#include <libpq-fe.h>       // Conexión con PostgreSQL

#include <sys/types.h>
#include <sys/socket.h>     // API de sockets TCP
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstdlib>
#include <cerrno>

using namespace std;

// Parámetros de BD y servidor
#define DB_HOST "10.0.20.20"
#define DB_USER "servidor"
#define DB_PASS "1234"
#define DB_NAME "datasets"
#define PORT    8080

// Representa un vector numérico del dataset
typedef vector<double> Point;

// Estructura recibida desde el cliente con parámetros de K-means
struct KMeansRequest {
    int k;
    int max_iters;
    int mode;
};

// Estructura enviada al cliente con información del resultado
struct ResponseHeader {
    double cpu_time;
    int    iterations;
    int    k;
    int    dim;
};

// Distancia euclidiana al cuadrado (sin sqrt para mejorar rendimiento)
double distancia_sq(const Point& p1, const Point& p2) {
    double sum = 0.0;
    for (size_t i = 0; i < p1.size(); ++i) {
        double diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    return sum;
}

// Carga del dataset completo desde la base de datos
// Se realiza solo una vez antes de ejecutar el algoritmo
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

    // Consulta de datos (todas las filas, todas las columnas del dataset)
    PGresult* res = PQexec(conn, "SELECT v1, v2, v3, v4, v5 FROM dataset1;");
    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        cerr << "[ERROR DB] Fallo en query: " << PQerrorMessage(conn) << endl;
        PQclear(res);
        PQfinish(conn);
        return datos;
    }

    int filas = PQntuples(res);
    dim = PQnfields(res);

    // Conversión de cada fila a un vector de doubles
    for (int i = 0; i < filas; i++) {
        Point p;
        for (int j = 0; j < dim; j++) {
            p.push_back(std::stod(PQgetvalue(res, i, j)));
        }
        datos.push_back(p);
    }

    PQclear(res);
    PQfinish(conn);

    cout << "[DB] Datos cargados: " << datos.size() << " vectores de " << dim << " dimensiones." << endl;
    return datos;
}

// Implementación paralela de K-means
// Paraleliza la fase más costosa: asignación de puntos a centroides
void ejecutar_kmeans_paralelo(int K, int max_iters, int socket_cliente) {
    int dim = 0;
    vector<Point> puntos = cargar_dataset(dim);
    if (puntos.empty() || dim == 0) return;

    size_t num_puntos = puntos.size();

    // Inicialización simple: los primeros K puntos como centroides iniciales
    vector<Point> centroides(K);
    for (int i = 0; i < K; ++i) centroides[i] = puntos[i];

    vector<int> asignaciones(num_puntos, -1);
    vector<int> conteos_final(K, 0);

    double start_time = omp_get_wtime();
    int iter_real = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        bool hubo_cambios = false;

        // Asignación paralelizada: cada hilo procesa una parte del dataset
        #pragma omp parallel for schedule(static) reduction(||:hubo_cambios)
        for (size_t i = 0; i < num_puntos; ++i) {
            double min_dist = numeric_limits<double>::max();
            int mejor_cluster = -1;

            // Búsqueda del centroide más cercano
            for (int j = 0; j < K; ++j) {
                double dist = distancia_sq(puntos[i], centroides[j]);
                if (dist < min_dist) {
                    min_dist = dist;
                    mejor_cluster = j;
                }
            }

            // Cambiar asignación si es necesario
            if (asignaciones[i] != mejor_cluster) {
                asignaciones[i] = mejor_cluster;
                hubo_cambios = true;
            }
        }

        // Recalcular centroides sumando todos los puntos asignados
        vector<Point> nuevas_sumas(K, Point(dim, 0.0));
        vector<int> conteos(K, 0);

        for (size_t i = 0; i < num_puntos; ++i) {
            int id = asignaciones[i];
            conteos[id]++;
            for (int d = 0; d < dim; ++d)
                nuevas_sumas[id][d] += puntos[i][d];
        }

        // Actualización final de centroides
        for (int j = 0; j < K; ++j)
            if (conteos[j] > 0)
                for (int d = 0; d < dim; ++d)
                    centroides[j][d] = nuevas_sumas[j][d] / conteos[j];

        conteos_final = conteos;
        iter_real = iter + 1;

        // Si no hubo cambios, el algoritmo converge
        if (!hubo_cambios) break;
    }

    double end_time = omp_get_wtime();
    double tiempo_total = end_time - start_time;

    // Preparar resultado para el cliente
    ResponseHeader header;
    header.cpu_time = tiempo_total;
    header.iterations = iter_real;
    header.k = K;
    header.dim = dim;

    // Envío por socket: primero el header y luego los conteos
    send(socket_cliente, &header, sizeof(header), 0);
    send(socket_cliente, conteos_final.data(), K * sizeof(int), 0);

    cout << "MODO: PARALELO - Tiempo: " << tiempo_total << " segundos" << endl;
}

// Servidor TCP que atiende múltiples solicitudes del cliente
int main() {
    int server_fd, new_socket;
    struct sockaddr_in address;
    int opt = 1;
    socklen_t addrlen = sizeof(address);

    // Crear socket del servidor
    if ((server_fd = socket(AF_INET, SOCK_STREAM, 0)) == -1) exit(EXIT_FAILURE);

    // Permite reusar el puerto sin esperar timeout
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt, sizeof(opt));

    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(PORT);

    bind(server_fd, (struct sockaddr*)&address, sizeof(address));

    // Esperar conexiones de clientes
    listen(server_fd, 5);

    cout << "Servidor K-Means (PARALELO) escuchando en puerto " << PORT << endl;

    while (true) {
        // Aceptar una conexión entrante
        new_socket = accept(server_fd, (struct sockaddr*)&address, &addrlen);

        // Recibir parámetros de ejecución
        KMeansRequest req;
        read(new_socket, &req, sizeof(req));

        // Ejecutar K-means en modo paralelo
        ejecutar_kmeans_paralelo(req.k, req.max_iters, new_socket);

        close(new_socket);
    }

    close(server_fd);
    return 0;
}
