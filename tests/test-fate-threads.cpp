// GGML_FATE_THREADS=1: an abort lists every thread with what it waits for; without the setting nothing is listed.

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pipe[2];

static void * stuck_reader(void *) {
    char b;
    (void) !read(g_pipe[0], &b, 1);
    return nullptr;
}

static bool in_read(long tid) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/task/%ld/syscall", tid);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return false;
    }
    long nr = -1;
    const bool ok = fscanf(f, "%ld", &nr) == 1 && nr == SYS_read;
    fclose(f);
    return ok;
}

// the child aborts with a thread blocked in a read of a pipe; returns its stderr
static std::string run_child(bool fate, long * tid_out) {
    int out[2];
    int tid_pipe[2];
    if (pipe(out) != 0 || pipe(tid_pipe) != 0) {
        perror("pipe");
        exit(1);
    }
    fflush(stdout); // the child's abort flushes stdout, which would print the parent's buffered lines again
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(out[1], STDERR_FILENO);
        close(out[0]);
        close(tid_pipe[0]);
        setenv("GGML_NO_BACKTRACE", "1", 1);
        if (fate) {
            setenv("GGML_FATE_THREADS", "1", 1);
        } else {
            unsetenv("GGML_FATE_THREADS");
        }
        if (pipe(g_pipe) != 0) {
            _exit(2);
        }
        pthread_t t;
        pthread_create(&t, nullptr, stuck_reader, nullptr);
        // the reader's tid: the thread of this process that sits in read
        long tid = -1;
        for (int tries = 0; tries < 2000 && tid < 0; ++tries) {
            DIR * dir = opendir("/proc/self/task");
            for (dirent * de = dir ? readdir(dir) : nullptr; de != nullptr && tid < 0; de = readdir(dir)) {
                const long cand = atol(de->d_name);
                if (cand > 0 && cand != getpid() && in_read(cand)) {
                    tid = cand;
                }
            }
            if (dir != nullptr) {
                closedir(dir);
            }
            usleep(1000);
        }
        (void) !write(tid_pipe[1], &tid, sizeof(tid));
        close(tid_pipe[1]);
        GGML_ABORT("test abort");
    }
    close(out[1]);
    close(tid_pipe[1]);
    (void) !read(tid_pipe[0], tid_out, sizeof(*tid_out));
    close(tid_pipe[0]);
    std::string text;
    char buf[4096];
    ssize_t n;
    while ((n = read(out[0], buf, sizeof(buf))) > 0) {
        text.append(buf, (size_t) n);
    }
    close(out[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
        fprintf(stderr, "child did not abort (status %d)\n", status);
        exit(1);
    }
    return text;
}

int main() {
    long tid = -1;
    const std::string on = run_child(true, &tid);
    if (tid < 0) {
        fprintf(stderr, "the reader thread never reached its read\n");
        return 1;
    }
    const std::string head = "fate: " + std::to_string(tid) + " ";
    const size_t at = on.find(head);
    const size_t eol = at == std::string::npos ? std::string::npos : on.find('\n', at);
    const std::string line = at == std::string::npos ? "" : on.substr(at, eol - at);
    if (line.empty() || line.find(" in read 0x") == std::string::npos || line.find(" -> pipe:[") == std::string::npos) {
        fprintf(stderr, "no line for the stuck reader %ld:\n%s\n", tid, on.c_str());
        return 1;
    }
    if (on.find("fate: ") == std::string::npos || on.find("test abort") == std::string::npos) {
        fprintf(stderr, "abort message missing:\n%s\n", on.c_str());
        return 1;
    }
    printf("on: %s\n", line.c_str());

    const std::string off = run_child(false, &tid);
    if (off.find("fate: ") != std::string::npos || off.find("test abort") == std::string::npos) {
        fprintf(stderr, "without the setting:\n%s\n", off.c_str());
        return 1;
    }
    printf("off: no thread lines\n");
    return 0;
}
#else
int main() {
    printf("skipped: needs /proc\n");
    return 0;
}
#endif
