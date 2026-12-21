// pcached FILE [OFF LEN]: MiB of FILE (or of its byte range) resident in the page cache (mincore over a read-only mapping)
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { perror(argv[1]); return 1; }
    void * m = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    size_t pg = 4096, n = (st.st_size + pg - 1) / pg, c = 0;
    size_t lo = argc > 3 ? strtoull(argv[2], NULL, 10) / pg : 0;
    size_t hi = argc > 3 ? (strtoull(argv[2], NULL, 10) + strtoull(argv[3], NULL, 10) + pg - 1) / pg : n;
    if (hi > n) hi = n;
    unsigned char * v = malloc(n);
    if (!v || mincore(m, st.st_size, v) != 0) { perror("mincore"); return 1; }
    for (size_t i = lo; i < hi; ++i) c += v[i] & 1;
    printf("%zu\n", c * pg >> 20);
    return 0;
}
