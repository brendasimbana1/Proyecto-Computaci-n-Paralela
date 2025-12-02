#!/usr/bin/env python3
import socket
import struct

HOST = "10.0.10.1"
PORT = 8080
MODE = 1  # Modo enviado al servidor

def recvall(sock, nbytes):
    # Lee datos completos del socket
    data = bytearray()
    while len(data) < nbytes:
        paquete = sock.recv(nbytes - len(data))
        if not paquete:
            raise ConnectionError("Conexión cerrada antes de tiempo")
        data.extend(paquete)
    return bytes(data)

def pedir_entero_positivo(mensaje):
    # Pide un entero válido
    while True:
        try:
            valor = int(input(mensaje).strip())
            if valor > 0:
                return valor
            print("Debe ser positivo.")
        except ValueError:
            print("Número inválido.")

def main():
    # Parámetros del usuario
    k = pedir_entero_positivo("Ingrese K: ")
    max_iters = pedir_entero_positivo("Ingrese máximo de iteraciones: ")

    # Conexión con servidor
    with socket.create_connection((HOST, PORT)) as sock:
        print(f"\nConectado a {HOST}:{PORT}")

        # Envío de solicitud
        req_fmt = struct.Struct("@iii")
        sock.sendall(req_fmt.pack(k, max_iters, MODE))

        # Recepción del encabezado
        header_fmt = struct.Struct("@diii4x")
        cpu_time, iterations, k_server, dim = header_fmt.unpack(
            recvall(sock, header_fmt.size)
        )

        print("\n=== HEADER ===")
        print(f"Tiempo CPU: {cpu_time:.6f}")
        print(f"Iteraciones: {iterations}")
        print(f"K: {k_server}")
        print(f"Dimensión: {dim}")

        # Recepción de cardinalidades
        card_bytes = recvall(sock, 4 * k_server)
        card_fmt = struct.Struct("@" + "i" * k_server)
        cardinalidades = card_fmt.unpack(card_bytes)

        print("\n=== CARDINALIDADES ===")
        for i, c in enumerate(cardinalidades):
            print(f"Cluster {i}: {c}")

        print("\nCliente finalizado.")

if __name__ == "__main__":
    main()
