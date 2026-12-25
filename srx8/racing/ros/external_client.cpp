// Example client for the "external" driver in C++: follow the gap.
//   g++ -O2 -o /tmp/external_client racing/ros/external_client.cpp && /tmp/external_client [port]
//   Windows, in the "x64 Native Tools Command Prompt":  cl /O2 /EHsc racing\ros\external_client.cpp && external_client.exe [port]
#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

const float PI = 3.14159265f;
struct Command { char magic[4]; uint32_t step, car; float steer, speed; };
struct Sensors { char magic[4]; uint32_t step, car, n; float time, steer_cmd, speed_cmd, wheel_speed, accel[3], gyro[3], x, y, yaw, range[2048]; };

int main(int argc, char** argv) {
#ifdef _WIN32
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
    SOCKET fd = socket(AF_INET, SOCK_DGRAM, 0); DWORD wait = 1000;           // ms
#else
    int fd = socket(AF_INET, SOCK_DGRAM, 0); timeval wait{1, 0};
#endif
    sockaddr_in sim{}; sim.sin_family = AF_INET; sim.sin_port = htons(argc > 1 ? atoi(argv[1]) : 47900); sim.sin_addr.s_addr = inet_addr("127.0.0.1");
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&wait, sizeof wait);
    static Sensors s; bool started = false;
    for (int silent = 0; silent < (started ? 5 : 60);) {
        if (recv(fd, (char*)&s, sizeof s, 0) < 0) {                       // say hello until the simulator answers
#ifdef _WIN32
            if (WSAGetLastError() == WSAECONNRESET) Sleep(1000);   // nobody listens yet: Windows reports it at once
#endif
            Command hello{{'U', 'R', 'C', '1'}, 0xFFFFFFFFu, 0, 0, 0}; sendto(fd, (const char*)&hello, sizeof hello, 0, (sockaddr*)&sim, sizeof sim); ++silent; continue;
        }
        started = true; silent = 0;
        float total = 0, weighted = 0, front = 30;
        for (uint32_t i = 0; i < s.n; ++i) {                       // beam i: -135 + 270 i/(n-1) degrees
            float a = (-135 + 270.f * i / (s.n - 1)) * PI / 180;
            if (std::fabs(a) < 1.75f) { float w = std::pow(std::min(s.range[i], 3.f), 4); total += w; weighted += w * a; }
        }
        float steer = std::max(-0.29f, std::min(0.29f, 0.8f * weighted / total));
        for (uint32_t i = 0; i < s.n; ++i)
            if (std::fabs((-135 + 270.f * i / (s.n - 1)) * PI / 180 - steer) < 0.1f) front = std::min(front, s.range[i]);
        Command c{{'U', 'R', 'C', '1'}, s.step, s.car, steer, std::max(1.f, std::min(2.f, 0.5f + 0.6f * front))};
        sendto(fd, (const char*)&c, sizeof c, 0, (sockaddr*)&sim, sizeof sim);
    }
    std::puts("simulator silent, done");
}
