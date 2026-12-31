#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/base64.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
namespace engine = tela::engine;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::MultipartPart;
using tela::serve_test::OwnedSocket;
using tela::serve_test::SseClient;

void write_bytes_file(const fs::path& path, std::string_view data) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    if (!data.empty()) {
        require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite failed");
    }
    require(std::fclose(fp) == 0, "fclose failed");
}

std::string make_safetensors_bytes(const nlohmann::json& metadata = nlohmann::json::object(),
                                   std::string_view tensor_name = "video",
                                   std::string_view payload = std::string_view("\x00\x00\x00\x00", 4)) {
    nlohmann::json hdr;
    hdr["__metadata__"] = metadata;
    hdr[std::string(tensor_name)] = {
        {"dtype", "F32"},
        {"shape", nlohmann::json::array({1})},
        {"data_offsets", nlohmann::json::array({0, payload.size()})},
    };
    const std::string hdr_str = hdr.dump();
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
    std::string out;
    out.resize(8);
    std::memcpy(out.data(), &hdr_len, 8);
    out += hdr_str;
    out.append(payload.data(), payload.size());
    return out;
}

std::string to_data_uri(std::string_view mime, std::string_view bytes) {
    return "data:" + std::string(mime) + ";base64," + tela::base64::encode(bytes);
}

nlohmann::json wait_terminal_job(int port, const std::string& id,
                                 std::span<const Header> hdrs = {}) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        const ClientResponse r = tela::serve_test::request(port, "GET", "/v1/videos/" + id, hdrs);
        require(r.status == 200, "poll GET /v1/videos/{id} must return 200");
        const nlohmann::json j = nlohmann::json::parse(r.body);
        const std::string st = j.value("status", "");
        if (st == "completed" || st == "failed") return j;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("timed out waiting for video job " + id);
}

std::size_t count_files_with_ext(const fs::path& dir, std::string_view ext) {
    std::size_t n = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ext) ++n;
    }
    return n;
}

void test_decode_unset_returns_501() {
    serve::RenderBackend backend;
    serve::ServerOptions cfg;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse r = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", std::span<const Header>(&ct_json, 1),
        nlohmann::json{{"segments", nlohmann::json::array({to_data_uri("application/x-safetensors", h3)})}}
            .dump());
    require(r.status == 501, "unset decode_latents backend must return 501");
    require(nlohmann::json::parse(r.body)["error"]["code"] == "not_implemented",
            "501 error.code == not_implemented");
    server.stop();
}

void test_decode_validation_matrix_and_no_path_leak() {
    check::ScratchDir work("serve_decode_val_work");
    check::ScratchDir local_src("serve_decode_val_local");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_legacy = make_safetensors_bytes({{"format", "tela_av_latent_v1"}});
    const std::string magi2 = make_safetensors_bytes({{"family", "magi2"}});
    const std::string unknown_fam = make_safetensors_bytes({{"family", "foobar"}});
    const std::string no_meta = make_safetensors_bytes({});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);
    const std::string h3_octet = to_data_uri("application/octet-stream", h3_legacy);
    const std::string magi2_uri = to_data_uri("application/x-safetensors", magi2);

    const fs::path local_h3_1 = local_src.dir / "seg1.safetensors";
    const fs::path local_h3_2 = local_src.dir / "seg2.safetensors";
    write_bytes_file(local_h3_1, h3);
    write_bytes_file(local_h3_2, h3);

    int seen_calls = 0;
    engine::DecodeBuild last_build;
    serve::RenderBackend backend;
    backend.default_video_encode = {21, "yuv444p", "libx264", "slow"};
    backend.decode_family_caps = [](std::string_view raw) -> serve::RenderBackend::DecodeFamilyCaps {
        if (raw == "h3" || raw == "tela_av_latent_v1") {
            return {true, "h3", 64, 24.0, {}};
        }
        if (raw == "magi2") {
            return {true, "magi2", 256, 25.0, {12.5, 25.0}};
        }
        return {};
    };
    backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
        ++seen_calls;
        last_build = b;
        write_bytes_file(b.output, "DECODED_BYTES");
        engine::DecodeSummary ds{};
        ds.family = "h3";
        ds.segments = static_cast<int>(b.inputs.size());
        ds.overlap_frames.push_back(5);
        ds.frames = 49;
        ds.width = 640;
        ds.height = 360;
        ds.has_audio = true;
        ds.latent_only = (b.output.extension() == ".safetensors");
        ds.decode_ms = 12.5;
        ds.elapsed_ms = 15.0;
        return ds;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.allow_local_paths = false;
    cfg.max_body_mb = 2;
    cfg.api_key = "k-decode";
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const Header auth{"Authorization", "Bearer k-decode"};
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 2> hdrs = {auth, ct_json};
    const std::string work_str = tela::parse::utf8_from_path(work.dir);

    auto expect_400_no_leak = [&](const std::string& body, std::string_view label) {
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/v1/videos/decode", hdrs, body);
        require(r.status == 400, std::string(label) + " expected 400, got " + std::to_string(r.status));
        require(r.body.find(work_str) == std::string::npos,
                std::string(label) + " must not leak server work_dir path");
    };

    // Route basics & auth & 413
    require(tela::serve_test::request(port, "POST", "/v1/videos/decode",
                                      std::span<const Header>(&ct_json, 1), "{}")
                .status == 401,
            "missing auth -> 401");
    require(tela::serve_test::request(port, "GET", "/v1/videos/decode",
                                      std::span<const Header>(&auth, 1))
                .status == 405,
            "GET /v1/videos/decode -> 405");
    require(tela::serve_test::request(port, "DELETE", "/v1/videos/decode",
                                      std::span<const Header>(&auth, 1))
                .status == 405,
            "DELETE /v1/videos/decode -> 405");
    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        const std::string wire =
            "POST /v1/videos/decode HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer k-decode\r\n"
            "Content-Type: application/json\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: " +
            std::to_string((std::size_t{2} << 20) + 1024u) +
            "\r\nConnection: close\r\n\r\n";
        require(tela::serve_test::send_all(sock.get(), wire, 5000), "send oversized decode CL");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized body -> 413");
    }

    // Bad input shapes
    expect_400_no_leak(R"({})", "missing segments");
    expect_400_no_leak(R"({"segments":[]})", "empty segments");
    expect_400_no_leak(R"({"segments":"not-an-array"})", "segments not array");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"latents", {h3_uri}}}.dump(),
                       "both segments and latents");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"output_format", "mp4"}, {"format", "mp4"}}.dump(),
                       "both output_format and format");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"unknown_key", 1}}.dump(),
                       "unknown top-level key");
    expect_400_no_leak(
        nlohmann::json{{"segments", {{{"data", h3_uri}, {"bogus", 1}}}}}.dump(),
        "unknown segment object field");
    expect_400_no_leak(nlohmann::json{{"segments", {""}}}.dump(), "empty segment string");
    expect_400_no_leak(nlohmann::json{{"segments", {"data:application/x-safetensors,abc"}}}.dump(),
                       "non-base64 data URI");
    expect_400_no_leak(
        nlohmann::json{{"segments", {tela::parse::utf8_from_path(local_h3_1)}}}.dump(),
        "local path rejected when allow_local_paths=false");

    // Safetensors header preflight (corrupt / 0-byte / truncated / missing meta / mixed / unsupported)
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", "not-safetensors")}}}.dump(),
        "corrupt safetensors");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", "")}}}.dump(),
        "empty safetensors bytes");
    std::string trunc = h3;
    trunc.resize(12);
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", trunc)}}}.dump(),
        "truncated safetensors");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", no_meta)}}}.dump(),
        "missing family metadata");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", unknown_fam)}}}.dump(),
        "unsupported family");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, magi2_uri}}}.dump(), "mixed h3 and magi2");

    // Family segment limits (65 for H3, 257 for MAGI-2)
    {
        nlohmann::json arr = nlohmann::json::array();
        for (int i = 0; i < 65; ++i) arr.push_back(h3_uri);
        expect_400_no_leak(nlohmann::json{{"segments", arr}}.dump(), "h3 > 64 segments");
    }
    {
        nlohmann::json arr = nlohmann::json::array();
        for (int i = 0; i < 257; ++i) arr.push_back(magi2_uri);
        expect_400_no_leak(nlohmann::json{{"segments", arr}}.dump(), "magi2 > 256 segments");
    }

    // Overlap rules
    expect_400_no_leak(
        nlohmann::json{{"segments", {{{"data", h3_uri}, {"overlap", 5}}}}}.dump(),
        "overlap on segment 0");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri}}, {"overlaps", {5}}}.dump(),
        "overlaps[0] non-null");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlaps", {nullptr}}}.dump(),
        "overlaps length mismatch");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, {{"data", h3_uri}, {"overlap", 5}}}},
                       {"overlaps", {nullptr, 22}}}
            .dump(),
        "conflicting overlaps and per-item overlap");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", 0}}.dump(), "overlap=0");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", -5}}.dump(), "overlap=-5");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", 5.5}}.dump(), "overlap float");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", true}}.dump(), "overlap bool");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", "bogus"}}.dump(),
        "overlap non-numeric string");

    // Output format & video_encode & fps & options allowlist
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"output_format", "gif"}}.dump(),
                       "unsupported output_format");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"output_format", "webm"}}.dump(),
                       "webm rejected until VideoWriter supports VP8/VP9/AV1");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"crf", 52}}.dump(), "crf out of range");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"pix_fmt", "rgb24"}}.dump(),
                       "invalid pix_fmt");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"video_codec", "vp9"}}.dump(),
                       "invalid video_codec");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"fps", 25}}.dump(),
                       "fps rejected on h3");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", 30}}.dump(),
                       "fps=30 rejected on magi2");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", 0}}.dump(), "fps=0");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", true}}.dump(), "fps bool");
    expect_400_no_leak(
        nlohmann::json{{"segments", {magi2_uri}}, {"fps", 25}, {"options", {"fps=12.5"}}}.dump(),
        "duplicate fps across field and options");
    for (const char* denied : {"models=/tmp", "spill-dir=/tmp", "device=0", "vram-budget=8",
                               "ram-budget=16", "quant=vae-video-dec=int8", "audio-vae=/a",
                               "turbo-vae=/t", "video-vae-decode=/v", "image-vae=/i",
                               "audio-latent-stats=/s"}) {
        expect_400_no_leak(
            nlohmann::json{{"segments", {h3_uri}}, {"options", {denied}}}.dump(), denied);
    }

    // No temp .safetensors files leaked after all rejected requests
    require(count_files_with_ext(work.dir, ".safetensors") == 0,
            "rejected requests must not leave temp .safetensors files");
    require(seen_calls == 0, "no rejected request may reach decode_latents callback");

    // Valid JSON request with legacy format-only H3, overlap fallback, and server video_encode inheritance + partial override
    {
        const ClientResponse ok = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{
                {"latents",
                 {h3_uri, h3_octet, {{"data", h3_uri}, {"overlap", "auto"}}}},
                {"overlap", 22},
                {"overlaps", {nullptr, nullptr, nullptr}},
                {"crf", 16},
            }
                .dump());
        require(ok.status == 202,
                "valid JSON decode request must return 202, got " + std::to_string(ok.status) +
                    ": " + ok.body);
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "decode job completed");
        require(done["family"] == "h3" && done["segments"] == 3 &&
                    done["overlap_frames"] == nlohmann::json::array({5}) &&
                    done["has_audio"] == true && done["latent_only"] == false &&
                    done["output_format"] == "mp4" && done["size"] == "640x360" &&
                    done["frames"] == 49 && done["seconds"] == "2" &&
                    done["width"] == 640 && done["height"] == 360 &&
                    done["tela"]["decode_ms"] == 12.5,
                "decode meta_json fields merged into job response");
        require(last_build.inputs.size() == 3, "3 inputs forwarded");
        require(last_build.inputs[0].overlap_frames == -1, "seg 0 overlap stays auto/-1");
        require(last_build.inputs[1].overlap_frames == 22, "seg 1 inherits global overlap=22");
        require(last_build.inputs[2].overlap_frames == -1,
                "seg 2 explicit 'auto' overrides global overlap");
        require(last_build.inputs[0].path.extension() == ".safetensors" &&
                    last_build.inputs[1].path.extension() == ".safetensors",
                "data URI inputs materialized with .safetensors extension");
        require(last_build.video_encode.crf == 16 &&
                    last_build.video_encode.pix_fmt == "yuv444p" &&
                    last_build.video_encode.codec == "libx264" &&
                    last_build.video_encode.preset == "slow",
                "per-request crf overrides while unset fields inherit server defaults");
        require(count_files_with_ext(work.dir, ".safetensors") == 0,
                "uploaded temp .safetensors deleted after job completion");
    }

    // Valid MAGI-2 with options: ["fps=12.5"]
    {
        const ClientResponse ok = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {magi2_uri}}, {"options", {"fps=12.5"}}}.dump());
        require(ok.status == 202, "magi2 fps=12.5 via options -> 202");
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "magi2 decode completed");
        require(last_build.options.size() == 1 && last_build.options[0] == "fps=12.5",
                "fps=12.5 forwarded in options");
    }

    // Multipart upload saves with .safetensors extension + accepts aliases
    {
        const std::array<MultipartPart, 3> parts = {{
            {"segments[]", "s1.bin", "application/octet-stream", h3},
            {"segments[]", "s2.safetensors", "application/x-safetensors", h3},
            {"overlaps", "", "", "[null, 5]"},
        }};
        const auto [ct, body] = tela::serve_test::build_multipart(parts);
        const std::array<Header, 2> mp_hdrs = {auth, Header{"Content-Type", ct}};
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/v1/videos/decode", mp_hdrs, body);
        require(r.status == 202, "multipart segments[] upload -> 202");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "multipart decode completed");
        require(last_build.inputs.size() == 2 &&
                    last_build.inputs[0].path.extension() == ".safetensors" &&
                    last_build.inputs[1].path.extension() == ".safetensors" &&
                    last_build.inputs[1].overlap_frames == 5,
                "multipart uploads always materialize as .safetensors with overlaps applied");
    }

    server.stop();

    // allow_local_paths = true
    {
        engine::DecodeBuild lp_build;
        serve::RenderBackend lp_backend;
        lp_backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
            lp_build = b;
            write_bytes_file(b.output, "LP_OK");
            engine::DecodeSummary ds{};
            ds.family = "h3";
            ds.segments = static_cast<int>(b.inputs.size());
            return ds;
        };
        serve::ServerOptions lp_cfg;
        lp_cfg.allow_local_paths = true;
        serve::Server lp_srv(std::move(lp_backend), lp_cfg);
        lp_srv.start();
        const int lp_port = lp_srv.port();

        const std::string p1 = tela::parse::utf8_from_path(local_h3_1);
        const std::string p2 = tela::parse::utf8_from_path(local_h3_2) + ":overlap=5";
        const std::array<Header, 1> jhdr = {ct_json};
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1 + ":overlap=5", p2}}}.dump())
                    .status == 400,
                ":overlap= on segment 0 rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1, p2 + ":overlap=22"}}}.dump())
                    .status == 400,
                "duplicate :overlap= rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1, p1 + ":bogus=1"}}}.dump())
                    .status == 400,
                "unknown modifier rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {tela::parse::utf8_from_path(local_src.dir / "nope.safetensors")}}}.dump())
                    .status == 400,
                "missing local path rejected");

        const ClientResponse ok = tela::serve_test::request(
            lp_port, "POST", "/v1/videos/decode", jhdr,
            nlohmann::json{{"segments", {p1, p2}}}.dump());
        require(ok.status == 202, "local path with :overlap=5 accepted when allow_local_paths=true");
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        require(wait_terminal_job(lp_port, vid)["status"] == "completed",
                "local path decode completed");
        require(lp_build.inputs.size() == 2 && lp_build.inputs[1].overlap_frames == 5,
                "local path overlap parsed");
        lp_srv.stop();
    }
}

void test_output_formats_mime_variant_remix_and_phase_preservation() {
    check::ScratchDir work("serve_decode_fmt_work");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);

    serve::RenderBackend backend;
    backend.decode_latents = [](const engine::DecodeBuild& b, const serve::RenderContext&) {
        if (b.output.extension() == ".webp") {
            // Simulate empty artifact check
            return engine::DecodeSummary{};
        }
        if (b.inputs.size() == 2) {
            throw tela::parse::ValidationError("overlap mismatch in test", "overlap");
        }
        write_bytes_file(b.output, "ART:" + b.output.extension().string());
        engine::DecodeSummary ds{};
        ds.family = "h3";
        ds.segments = 1;
        ds.latent_only = (b.output.extension() == ".safetensors");
        return ds;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.initially_ready = false;  // ModelPhase starts unloaded
    cfg.start_free = true;        // LifecycleGate stays open (like tela serve --start-free)
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    struct FmtCase {
        const char* fmt;
        const char* ext;
        const char* mime;
        bool is_video;
    };
    const std::array<FmtCase, 8> cases = {{
        {"mp4", ".mp4", "video/mp4", true},
        {"mov", ".mov", "video/quicktime", true},
        {"mkv", ".mkv", "video/x-matroska", true},
        {"avi", ".avi", "video/x-msvideo", true},
        {"png", ".png", "image/png", false},
        {"jpg", ".jpg", "image/jpeg", false},
        {"jpeg", ".jpeg", "image/jpeg", false},
        {"safetensors", ".safetensors", "application/x-safetensors", false},
    }};

    std::string st_vid;
    for (const FmtCase& c : cases) {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri}}, {"output_format", c.fmt}}.dump());
        require(r.status == 202, std::string("decode format ") + c.fmt + " -> 202, got " +
                                     std::to_string(r.status) + ": " + r.body);
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        require(wait_terminal_job(port, vid)["status"] == "completed",
                std::string("decode format ") + c.fmt + " completed");

        const ClientResponse dl =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content");
        require(dl.status == 200, std::string("content 200 for ") + c.fmt);
        require(dl.header("Content-Type") == c.mime,
                std::string("Content-Type mismatch for ") + c.fmt + ": " +
                    std::string(dl.header("Content-Type")));
        require(dl.header("Content-Disposition").find(vid + c.ext) != std::string::npos,
                std::string("Content-Disposition filename mismatch for ") + c.fmt);
        require(dl.body == std::string("ART:") + c.ext, "content body match");

        const ClientResponse var_res =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content?variant=video");
        require(var_res.status == (c.is_video ? 200 : 400),
                std::string("?variant=video status mismatch for ") + c.fmt);
        const ClientResponse var_bad =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content?variant=audio");
        require(var_bad.status == 400, "unknown ?variant=audio must return 400");

        if (!c.is_video) {
            const ClientResponse remix = tela::serve_test::request(
                port, "POST", "/v1/videos/" + vid + "/remix", hdrs, R"({"prompt":"again"})");
            require(remix.status == 400,
                    std::string("remix non-video artifact must return 400 for ") + c.fmt);
        }
        if (std::string_view(c.fmt) == "safetensors") st_vid = vid;
    }

    // Empty output artifact fails job cleanly
    {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri}}, {"output_format", "webp"}}.dump());
        require(r.status == 202, "empty output case queued");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        require(wait_terminal_job(port, vid)["status"] == "failed",
                "empty output artifact must fail job instead of completing");
    }

    // ValidationError inside decode_latents reports invalid_request_error (not server_error)
    {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"output_format", "safetensors"}}.dump());
        require(r.status == 202, "validation-fail decode -> 202");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        const nlohmann::json val_done = wait_terminal_job(port, vid);
        require(val_done["status"] == "failed" &&
                    val_done["error"]["code"] == "invalid_request_error",
                "decode ValidationError must report invalid_request_error, got: " + val_done.dump());
    }

    // phase_ must remain unloaded (vram_loaded=false) throughout stateless decode
    const ClientResponse health = tela::serve_test::request(port, "GET", "/health");
    require(health.status == 200, "/health 200");
    const nlohmann::json hj = nlohmann::json::parse(health.body);
    require(!hj["vram_loaded"].get<bool>(),
            "stateless decode must not transition DiT model phase to ready");
    require(hj["status"] == "ok", "/health status ok after decode");
    require(server.model_phase() == serve::ModelPhase::unloaded,
            "model_phase must remain unloaded after stateless decode");

    // DELETE while pinned /content stream stays intact
    serve::ArtifactPin pin = server.jobs().pin_artifact(st_vid);
    require(static_cast<bool>(pin), "pin safetensors artifact");
    const fs::path st_path = pin.local_path();
    require(tela::serve_test::request(port, "DELETE", "/v1/videos/" + st_vid).status == 200,
            "DELETE pinned safetensors job -> 200");
    require(fs::exists(st_path), "pinned safetensors file survives DELETE until pin releases");
    pin.release();
    for (int i = 0; i < 200 && fs::exists(st_path); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(!fs::exists(st_path), "safetensors file unlinked after final pin release");

    server.stop();
}

void test_decode_cancel_serialization_and_work_cap() {
    check::ScratchDir work("serve_decode_conc_work");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);

    std::mutex mu;
    std::condition_variable cv;
    bool hold_dec = true;
    bool dec_entered = false;
    std::atomic<int> in_worker{0};
    std::atomic<int> max_in_worker{0};

    auto track = [&] {
        const int cur = in_worker.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_in_worker.load(std::memory_order_acquire);
        while (cur > prev && !max_in_worker.compare_exchange_weak(prev, cur)) {
        }
    };

    serve::RenderBackend backend;
    backend.cancel_hook = [&] { cv.notify_all(); };
    backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext& ctx) {
        track();
        struct Leave {
            std::atomic<int>& c;
            ~Leave() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } leave{in_worker};

        write_bytes_file(b.output, "PARTIAL");
        {
            std::unique_lock lk(mu);
            if (hold_dec) {
                dec_entered = true;
                cv.notify_all();
                while (hold_dec && !ctx.check_cancelled()) {
                    cv.wait_for(lk, std::chrono::milliseconds(5));
                }
            }
        }
        if (ctx.check_cancelled()) throw std::runtime_error("cancelled");
        write_bytes_file(b.output, std::string(16u, 'S'));
        engine::DecodeSummary ds{};
        ds.family = "h3";
        ds.segments = 1;
        ds.latent_only = true;
        return ds;
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
        track();
        struct Leave {
            std::atomic<int>& c;
            ~Leave() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } leave{in_worker};
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        write_bytes_file(req.output_path, "VID");
        return serve::VideoRenderResult{8, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.max_work_mb = 1;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    // Cancel active decode via DELETE
    const ClientResponse c1 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(c1.status == 202, "cancel decode queued");
    const std::string cancel_id = nlohmann::json::parse(c1.body)["id"].get<std::string>();
    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return dec_entered; }),
                "decode did not enter");
    }
    const ClientResponse del =
        tela::serve_test::request(port, "DELETE", "/v1/videos/" + cancel_id);
    require(del.status == 200, "DELETE active decode -> 200");
    {
        std::lock_guard lk(mu);
        hold_dec = false;
    }
    cv.notify_all();
    // Wait until worker finishes unwinding cancelled job
    for (int i = 0; i < 200 && server.jobs().stats().in_progress > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    for (int i = 0; i < 200 && count_files_with_ext(work.dir, ".safetensors") > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(!fs::exists(work.dir / (cancel_id + ".safetensors")),
            "cancelled decode must unlink partial output");
    require(count_files_with_ext(work.dir, ".safetensors") == 0,
            "cancelled decode must clean temp uploads");

    // Concurrent decode + render must serialize (max_in_worker == 1)
    const ClientResponse d1 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    const ClientResponse v1 = tela::serve_test::request(
        port, "POST", "/v1/videos", hdrs, R"({"prompt":"seq"})");
    const ClientResponse d2 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(d1.status == 202 && v1.status == 202 && d2.status == 202, "concurrent jobs queued");
    require(wait_terminal_job(port, nlohmann::json::parse(d1.body)["id"])["status"] == "completed",
            "d1 completed");
    require(wait_terminal_job(port, nlohmann::json::parse(v1.body)["id"])["status"] == "completed",
            "v1 completed");
    require(wait_terminal_job(port, nlohmann::json::parse(d2.body)["id"])["status"] == "completed",
            "d2 completed");
    require(max_in_worker.load() == 1, "decode and render must never execute concurrently");
    server.stop();

    // max_work_mb = 1 evicts older completed 700 KiB decode artifacts
    serve::RenderBackend big_backend;
    big_backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
        write_bytes_file(b.output, std::string(700u << 10, 'B'));
        engine::DecodeSummary ds{};
        ds.family = "h3";
        ds.segments = 1;
        ds.latent_only = true;
        return ds;
    };
    serve::ServerOptions big_cfg;
    big_cfg.work_dir = work.dir;
    big_cfg.max_work_mb = 1;
    serve::Server big_server(std::move(big_backend), big_cfg);
    big_server.start();
    const int big_port = big_server.port();
    const ClientResponse b1 = tela::serve_test::request(
        big_port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(b1.status == 202, "b1 queued");
    require(wait_terminal_job(big_port, nlohmann::json::parse(b1.body)["id"])["status"] ==
                "completed",
            "b1 completed");
    const ClientResponse b2 = tela::serve_test::request(
        big_port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(b2.status == 202, "b2 queued");
    require(wait_terminal_job(big_port, nlohmann::json::parse(b2.body)["id"])["status"] ==
                "completed",
            "b2 completed");
    require(big_server.jobs().stats().total_work_bytes() <= (std::size_t{1} << 20),
            "max_work_mb must bound completed decode artifacts");
    big_server.stop();
}

}  // namespace

int main() {
    return check::run("serve_decode", [] {
        test_decode_unset_returns_501();
        test_decode_validation_matrix_and_no_path_leak();
        test_output_formats_mime_variant_remix_and_phase_preservation();
        test_decode_cancel_serialization_and_work_cap();
    });
}
