// Contrôle : lectures read_raw (posix_pread) vs ancienne méthode ifstream,
// identité des octets sur plusieurs offsets (dont >4 GiB et fin de shard),
// et débit mesuré. Utilisation : nc_io_check.exe <fichier.gguf|.dossier>
#include "nc_gguf.hpp"
#include <cstdio>
#include <chrono>
#include <vector>
using namespace strata::nemochonk;

static uint64_t fnv(const uint8_t* p, size_t n) {
    uint64_t h = 146959810393466560ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// Ancienne méthode (celle qui était en place sous Windows).
static bool old_ifstream_read(const std::string& path, uint64_t off, std::vector<uint8_t>& buf) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg((std::streamoff)off);
    ifs.read((char*)buf.data(), (std::streamsize)buf.size());
    return (bool)ifs;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: nc_io_check <gguf>\n"); return 1; }
    NcGgufDir g;
    std::string err;
    if (!g.open(argv[1], err)) { std::printf("open failed: %s\n", err.c_str()); return 1; }
    const std::string shard = g.shard_paths()[0];
    std::printf("shard: %s\n", shard.c_str());

    const char* names[] = {
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.20.ffn_up_exps.weight",   // >4 GiB
        "blk.27.ffn_down_exps.weight", // près de la fin des blocs
        "output_norm.weight",          // fin de shard
    };
    int fails = 0;
    for (const char* n : names) {
        const auto& tmap = g.tensors();
        auto it = tmap.find(n);
        if (it == tmap.end()) { std::printf("  SKIP %s (absent)\n", n); continue; }
        const auto& ti = it->second;
        std::vector<uint8_t> a(ti.nbytes), b(ti.nbytes);
        auto t0 = std::chrono::steady_clock::now();
        if (!g.read_tensor(n, a.data(), ti.nbytes, err)) { std::printf("  FAIL new %s: %s\n", n, err.c_str()); ++fails; continue; }
        auto t1 = std::chrono::steady_clock::now();
        if (!old_ifstream_read(shard, ti.file_offset, b)) { std::printf("  FAIL old %s\n", n); ++fails; continue; }
        uint64_t ha = fnv(a.data(), a.size()), hb = fnv(b.data(), b.size());
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double mbps = ms > 0 ? ((double)ti.nbytes / 1e6) / (ms / 1e3) : 0;
        std::printf("  %-28s off=%10llu size=%8zu  %s  (%.0f MB/s)\n",
                    n, (unsigned long long)ti.file_offset, (size_t)ti.nbytes,
                    ha == hb ? "IDENTIQUE" : "DIFFERENT", mbps);
        if (ha != hb) ++fails;
    }

    // Débit en bloc : 1 GiB lu via read_slice à un offset > 4 GiB.
    {
        const auto& t = g.tensors();
        auto it = t.find("blk.20.ffn_up_exps.weight");
        if (it != t.end()) {
            const auto& ti = it->second;
            size_t want = ti.nbytes < (size_t)800u * 1024 * 1024 ? ti.nbytes : (size_t)800u * 1024 * 1024;
            std::vector<uint8_t> buf(want);
            auto t0 = std::chrono::steady_clock::now();
            if (g.read_slice("blk.20.ffn_up_exps.weight", 0, buf.data(), want, err)) {
                auto t1 = std::chrono::steady_clock::now();
                double s = std::chrono::duration<double>(t1 - t0).count();
                std::printf("  bloc 1 GiB a %llu: %.0f MB/s\n",
                            (unsigned long long)ti.file_offset, (double)want / 1e6 / s);
            } else {
                std::printf("  FAIL bloc: %s\n", err.c_str()); ++fails;
            }
        }
    }
    std::printf(fails ? "ECHEC: %d\n" : "TOUT IDENTIQUE\n", fails ? fails : 0);
    return fails ? 1 : 0;
}
