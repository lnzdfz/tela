#include "serve/http.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr double k_default_video_fps = 24.0;
constexpr double k_default_video_seconds = 4.0;
constexpr std::string_view k_default_video_size = "720x1280";

std::optional<std::string_view> video_ref_fallback_ext(std::string_view norm) noexcept {
    if (norm == "input_reference" || norm == "image" || norm == "image[]" || norm == "images" ||
        norm == "ref" || norm == "refs") {
        return ".png";
    }
    if (norm == "video" || norm == "videos") return ".mp4";
    if (norm == "audio" || norm == "audios") return ".wav";
    return std::nullopt;
}

struct SseCounterPin {
    std::atomic<int>* counter = nullptr;

    explicit SseCounterPin(std::atomic<int>* c) noexcept : counter(c) {
        if (counter != nullptr) counter->fetch_add(1, std::memory_order_acq_rel);
    }
    ~SseCounterPin() noexcept {
        if (counter != nullptr) counter->fetch_sub(1, std::memory_order_acq_rel);
    }
    SseCounterPin(const SseCounterPin&) = delete;
    SseCounterPin& operator=(const SseCounterPin&) = delete;
};

struct ParsedVideoBody {
    const engine::Family* family = nullptr;
    std::optional<engine::ModelSpec> mspec;
    std::optional<std::string> size_val;
    std::optional<std::string> width_val;
    std::optional<std::string> height_val;
    std::string mask_path;
    std::string mask_suffix;
    std::vector<cli::ShotEntry> shots;
    bool has_preview = false;
    bool standalone_up = false;
};

constexpr std::size_t k_max_decode_segments = 256;

std::string artifact_ext_lower(const fs::path& path) {
    return parse::ascii_lower(parse::utf8_from_path(path.extension()));
}

bool is_video_artifact_ext(std::string_view ext) noexcept {
    return ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".avi";
}

std::string content_type_for_artifact_ext(std::string_view ext) noexcept {
    if (ext == ".mov") return "video/quicktime";
    if (ext == ".mkv") return "video/x-matroska";
    if (ext == ".avi") return "video/x-msvideo";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".safetensors") return "application/x-safetensors";
    return "video/mp4";
}

std::string normalize_decode_output_format(std::string_view raw) {
    const std::string low = parse::ascii_lower(parse::trim(raw));
    if (low == "webm") {
        throw cli::BadRequest(
            "output_format 'webm' is not supported because the video encoder currently only emits "
            "H.264 (use mp4, mov, mkv, or avi)",
            "output_format");
    }
    if (low == "mp4" || low == "mov" || low == "mkv" || low == "avi" ||
        low == "png" || low == "jpg" || low == "jpeg" || low == "webp" || low == "safetensors") {
        return "." + low;
    }
    throw cli::BadRequest(
        "unsupported output_format '" + std::string(parse::trim(raw)) +
            "' (expected mp4, mov, mkv, avi, png, jpg, jpeg, webp, or safetensors)",
        "output_format");
}

int parse_decode_overlap_string(std::string_view raw, std::string_view param) {
    const std::string low = parse::ascii_lower(parse::trim(raw));
    if (low == "auto") return -1;
    int frames = 0;
    if (!cli::read_integer(low, frames) || frames <= 0) {
        throw cli::BadRequest(
            "'" + std::string(param) +
                "' must be 'auto' or a positive integer (5 + 17k), got '" +
                std::string(parse::trim(raw)) + "'",
            std::string(param));
    }
    return frames;
}

int parse_decode_overlap_json(const nlohmann::json& v, std::string_view param) {
    if (v.is_string()) return parse_decode_overlap_string(v.get<std::string>(), param);
    if (v.is_number_integer() && !v.is_boolean()) {
        if (v.is_number_unsigned()) {
            const std::uint64_t u = v.get<std::uint64_t>();
            if (u == 0 || u > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
                throw cli::BadRequest("'" + std::string(param) + "' must be a positive integer",
                                      std::string(param));
            }
            return static_cast<int>(u);
        }
        const std::int64_t iv = v.get<std::int64_t>();
        if (iv <= 0 || iv > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw cli::BadRequest("'" + std::string(param) + "' must be a positive integer",
                                  std::string(param));
        }
        return static_cast<int>(iv);
    }
    throw cli::BadRequest("'" + std::string(param) + "' must be 'auto' or a positive integer",
                          std::string(param));
}

double parse_decode_fps_string(std::string_view raw) {
    const std::string trimmed = std::string(parse::trim(raw));
    if (trimmed.empty()) throw cli::BadRequest("'fps' must not be empty", "fps");
    const double v = parse::number<double>("fps", raw, trimmed);
    if (!std::isfinite(v) || v <= 0.0) {
        throw cli::BadRequest("'fps' must be a positive finite number", "fps");
    }
    return v;
}

double parse_decode_fps_json(const nlohmann::json& v) {
    if (v.is_number() && !v.is_boolean()) {
        const double d = v.get<double>();
        if (!std::isfinite(d) || d <= 0.0) {
            throw cli::BadRequest("'fps' must be a positive finite number", "fps");
        }
        return d;
    }
    if (v.is_string()) return parse_decode_fps_string(v.get<std::string>());
    throw cli::BadRequest("'fps' must be a positive finite number", "fps");
}

std::string materialize_latent_bytes(const fs::path& work_dir, cli::ScopedTempFiles& temps,
                                     std::atomic<std::uint64_t>& seq, std::string_view bytes) {
    if (bytes.empty()) {
        throw cli::BadRequest("'segments' upload is empty", "segments");
    }
    const std::uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const fs::path dst =
        work_dir / parse::path_from_utf8("lat_" + std::to_string(n) + "_" +
                                         std::to_string(cli::random_seed()) + ".safetensors");
    std::FILE* fp = os::open_file_write(dst);
    const bool ok =
        fp != nullptr && (std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size());
    const bool closed = fp == nullptr || std::fclose(fp) == 0;
    if (!ok || !closed) {
        std::error_code ec;
        fs::remove(dst, ec);
        throw std::runtime_error("cannot write temporary latent file");
    }
    temps.paths.push_back(dst);
    return parse::utf8_from_path(dst);
}

engine::DecodeLatentInput resolve_latent_string(std::string_view raw, std::size_t index,
                                                 bool allow_local_paths,
                                                 const fs::path& work_dir,
                                                 cli::ScopedTempFiles& temps,
                                                 std::atomic<std::uint64_t>& seq,
                                                 bool& has_explicit_overlap) {
    has_explicit_overlap = false;
    if (raw.empty()) {
        throw cli::BadRequest("'segments' entry must not be empty", "segments");
    }
    if (raw.starts_with("data:")) {
        const std::size_t comma = raw.find(',');
        if (comma == std::string_view::npos) {
            throw cli::BadRequest("malformed data URI for 'segments'", "segments");
        }
        const std::string_view meta = raw.substr(5, comma - 5);
        if (parse::ascii_lower(meta).find(";base64") == std::string_view::npos) {
            throw cli::BadRequest("data URI for 'segments' must use ;base64", "segments");
        }
        const std::string decoded = cli::base64::decode(raw.substr(comma + 1));
        engine::DecodeLatentInput in;
        in.path = parse::path_from_utf8(materialize_latent_bytes(work_dir, temps, seq, decoded));
        return in;
    }
    if (!allow_local_paths) {
        throw cli::BadRequest(
            "local file paths are not allowed over HTTP for 'segments'; use multipart upload or data URI",
            "segments", 400, "invalid_value");
    }
    const std::vector<std::string_view> tokens = parse::split_colon_modifiers(raw);
    if (tokens.empty() || tokens[0].empty()) {
        throw cli::BadRequest("empty latent segment path", "segments");
    }
    engine::DecodeLatentInput in;
    in.path = parse::path_from_utf8(tokens[0]);
    for (std::size_t ti = 1; ti < tokens.size(); ++ti) {
        const std::string_view tok = tokens[ti];
        if (tok.empty()) {
            throw cli::BadRequest("empty modifier after ':' in segment entry", "segments");
        }
        const std::string low_tok = parse::ascii_lower(tok);
        if (low_tok.starts_with("overlap=")) {
            if (index == 0) {
                throw cli::BadRequest(":overlap= is not allowed on the first segment", "overlap");
            }
            if (has_explicit_overlap) {
                throw cli::BadRequest("duplicate :overlap= modifier in segment entry", "overlap");
            }
            has_explicit_overlap = true;
            in.overlap_frames = parse_decode_overlap_string(tok.substr(8), "overlap");
        } else {
            throw cli::BadRequest(
                "unknown segment modifier ':" + std::string(tok) + "' (expected :overlap=<N|auto>)",
                "segments");
        }
    }
    std::error_code ec;
    if (!fs::is_regular_file(in.path, ec)) {
        throw cli::BadRequest("latent segment file not found or not a regular file", "segments");
    }
    return in;
}

serve::RenderBackend::DecodeFamilyCaps probe_and_validate_latent_segments(
    std::span<const engine::DecodeLatentInput> inputs,
    const serve::RenderBackend& backend,
    std::string& family_name_out) {
    if (inputs.empty()) {
        throw cli::BadRequest("at least one latent segment is required", "segments");
    }
    auto lookup_caps = [&](std::string_view raw) -> serve::RenderBackend::DecodeFamilyCaps {
        if (backend.decode_family_caps) return backend.decode_family_caps(raw);
        serve::RenderBackend::DecodeFamilyCaps caps;
        caps.supported = true;
        caps.canonical_family = std::string(raw);
        caps.max_segments = k_max_decode_segments;
        caps.default_fps = k_default_video_fps;
        return caps;
    };

    serve::RenderBackend::DecodeFamilyCaps caps0;
    family_name_out.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        std::error_code ec;
        if (!fs::is_regular_file(inputs[i].path, ec)) {
            throw cli::BadRequest(
                std::format("segment {} file is missing or not a regular file", i), "segments");
        }
        std::optional<Safetensors> st_opt;
        try {
            st_opt.emplace(inputs[i].path);
        } catch (const std::exception& e) {
            throw cli::BadRequest(
                std::format("invalid safetensors file for segment {}: {}", i,
                            parse::strip_path_prefix(e.what(), inputs[i].path)),
                "segments");
        }
        const Safetensors& st = *st_opt;
        std::string raw_fam;
        if (const auto it = st.metadata().find("family"); it != st.metadata().end()) {
            raw_fam = parse::ascii_lower(parse::trim(it->second));
        }
        if (raw_fam.empty()) {
            const auto fmt_it = st.metadata().find("format");
            if (fmt_it != st.metadata().end() && parse::trim(fmt_it->second) == "tela_av_latent_v1") {
                raw_fam = "tela_av_latent_v1";
            } else {
                throw cli::BadRequest(
                    std::format("segment {} is missing 'family' metadata (expected a tela latent file)", i),
                    "segments");
            }
        }
        serve::RenderBackend::DecodeFamilyCaps cur_caps = lookup_caps(raw_fam);
        if (!cur_caps.supported) {
            throw cli::BadRequest(
                std::format("unsupported latent family '{}' for decode", raw_fam), "segments");
        }
        const std::string cur_fam =
            cur_caps.canonical_family.empty() ? raw_fam : cur_caps.canonical_family;
        if (i == 0) {
            family_name_out = cur_fam;
            caps0 = std::move(cur_caps);
        } else if (cur_fam != family_name_out) {
            throw cli::BadRequest(
                std::format("cannot mix latent families '{}' and '{}' across segments",
                            family_name_out, cur_fam),
                "segments");
        }
    }
    const std::size_t max_segs =
        caps0.max_segments > 0 ? std::min(caps0.max_segments, k_max_decode_segments)
                               : k_max_decode_segments;
    if (inputs.size() > max_segs) {
        throw cli::BadRequest(
            std::format("at most {} latent segments are supported for family '{}', got {}",
                        max_segs, family_name_out, inputs.size()),
            "segments");
    }
    return caps0;
}

void apply_decode_option_pair(std::string_view pair, std::optional<double>& fps_out) {
    const auto [raw_k, raw_v, has_eq] = parse::split_pair(pair, true);
    std::string key = parse::ascii_lower(parse::trim(raw_k));
    std::replace(key.begin(), key.end(), '_', '-');
    if (key.empty() || !has_eq) {
        throw cli::BadRequest("option entry must have key=value form", "options");
    }
    if (key == "fps") {
        if (fps_out.has_value()) {
            throw cli::BadRequest("duplicate 'fps' specified", "fps");
        }
        fps_out = parse_decode_fps_string(raw_v);
        return;
    }
    throw cli::BadRequest(
        "option '" + key +
            "' is configured at server startup and is not allowed per request on /v1/videos/decode",
        "options", 400, "invalid_value");
}

void apply_decode_multipart_options(std::string_view raw, std::optional<double>& fps_out) {
    const std::string_view trimmed = parse::trim(raw);
    if (trimmed.starts_with('[')) {
        nlohmann::json arr;
        try {
            arr = parse::json_checked(trimmed);
        } catch (const std::exception& e) {
            throw cli::BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options");
        }
        if (!arr.is_array()) {
            throw cli::BadRequest("'options' must be an array of strings", "options");
        }
        for (const auto& item : arr) {
            if (!item.is_string()) {
                throw cli::BadRequest("'options' entries must be strings", "options");
            }
            apply_decode_option_pair(item.get<std::string>(), fps_out);
        }
        return;
    }
    apply_decode_option_pair(trimmed, fps_out);
}

void parse_decode_overlaps_array(const nlohmann::json& arr,
                                 std::vector<std::optional<int>>& overlaps_out) {
    if (!arr.is_array()) {
        throw cli::BadRequest("'overlaps' must be an array", "overlaps");
    }
    overlaps_out.clear();
    overlaps_out.reserve(arr.size());
    for (std::size_t i = 0; i < arr.size(); ++i) {
        if (arr[i].is_null()) {
            overlaps_out.push_back(std::nullopt);
            continue;
        }
        if (i == 0) {
            throw cli::BadRequest("overlaps[0] must be null (no overlap before segment 0)",
                                  "overlaps");
        }
        overlaps_out.push_back(parse_decode_overlap_json(arr[i], "overlaps"));
    }
}

}  // namespace

void Server::on_videos_create(const HttpRequest& req, std::string_view remix_from,
                              AsyncResponseHandle handle, std::string_view req_id,
                              RouteId route_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, route_id, req_id, t0);
    if (!pin) return;

    cli::ScopedTempFiles temps;
    const cli::MediaResolver resolver = make_media_resolver(temps, false);
    JobSpec job;
    job.has_render_spec = true;

    std::string remix_model;
    std::string remix_size;
    int remix_width = 0;
    int remix_height = 0;
    int remix_frames = 0;
    std::optional<double> remix_seconds;
    std::string remix_preview;
    std::string remix_source_path;

    if (!remix_from.empty()) {
        ArtifactPin src_pin = jobs_.pin_artifact(remix_from);
        const std::optional<JobSnapshot> src_snap = jobs_.get(remix_from);
        if (!src_pin) {
            if (!src_snap.has_value()) {
                throw cli::BadRequest("video job not found: " + std::string(remix_from),
                                      "video_id", 404, "not_found");
            }
            throw cli::BadRequest("video job must be completed before remixing", "video_id", 400,
                                  "invalid_value");
        }
        const std::string src_ext = artifact_ext_lower(src_pin.local_path());
        if (!is_video_artifact_ext(src_ext)) {
            throw cli::BadRequest(
                "only video artifacts can be remixed (got '" + src_ext + "')", "video_id", 400,
                "invalid_value");
        }
        job.remixed_from_video_id = std::string(remix_from);
        remix_source_path = parse::utf8_from_path(src_pin.local_path());
        job.payload_json["remix_source_path"] = remix_source_path;
        job.ref_pins.push_back(std::move(src_pin));
        if (src_snap.has_value()) {
            remix_model = src_snap->model;
            if (src_snap->has_render_spec) {
                remix_size = src_snap->render_spec.size;
                remix_width = src_snap->render_spec.width;
                remix_height = src_snap->render_spec.height;
                remix_frames = src_snap->render_spec.frames;
                remix_seconds = src_snap->render_spec.seconds;
                remix_preview = src_snap->render_spec.preview;
            } else {
                remix_size = src_snap->size_label;
                remix_frames = src_snap->frames;
                if (src_snap->seconds > 0.0) remix_seconds = src_snap->seconds;
            }
        }
    }

    ParsedVideoBody parsed;
    if (is_multipart_request(req)) {
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) throw ServeError(mp.status, mp.error);

        resolve_model_or_default(find_multipart_value_ci(mp.form, "model"), remix_model,
                                 job.render_spec.model, parsed.family, parsed.mspec);
        MaskModifiers mask_mods{};
        bool has_prompt = false;

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (norm == "model") continue;
            if (try_parse_multipart_mask_mod(norm, part.bytes(), mask_mods)) continue;
            if (norm == "prompt") {
                cli::apply_spec_field(job.render_spec, "prompt", part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
                has_prompt = true;
            } else if (norm == "shots") {
                parsed.shots = cli::load_shots_json(std::string(part.bytes()),
                                                    cli::SpecMode::http_upload, parsed.family,
                                                    &resolver);
            } else if (norm == "preview") {
                const std::string low = parse::ascii_lower(parse::trim(part.bytes()));
                if (low == "true" || low == "1") {
                    job.render_spec.preview = "on";
                } else if (low == "false" || low == "0") {
                    job.render_spec.preview = "off";
                } else {
                    job.render_spec.preview = cli::validate_http_preview(part.bytes());
                }
                parsed.has_preview = true;
            } else if (norm == "size") {
                parsed.size_val = std::string(part.bytes());
            } else if (norm == "width") {
                parsed.width_val = std::string(part.bytes());
            } else if (norm == "height") {
                parsed.height_val = std::string(part.bytes());
            } else if (norm == "input_reference[image_url]") {
                job.render_spec.refs.push_back(
                    resolver.resolve_media("input_reference", part.bytes(), ".png"));
            } else if (norm == "input_reference[file_id]") {
                throw cli::BadRequest(
                    "Files API 'file_id' is not supported for 'input_reference'; pass a data URI or multipart upload",
                    "input_reference", 400, "invalid_value");
            } else if (const auto ext = video_ref_fallback_ext(norm)) {
                job.render_spec.refs.push_back(materialize_or_resolve_part(resolver, part, *ext));
            } else if (norm == "mask" || norm == "inpaint_mask") {
                const std::string low = parse::ascii_lower(parse::trim(part.bytes()));
                if (norm == "mask" && !part.is_binary() && (low == "off" || low == "none")) {
                    cli::apply_spec_field(job.render_spec, part.name, part.bytes(),
                                          cli::SpecMode::http_upload, parsed.family, &resolver);
                } else {
                    assign_mask_once(parsed.mask_path,
                                     materialize_or_resolve_part(resolver, part, ".png"),
                                     part.name);
                }
            } else if (norm == "options" || norm == "options[]") {
                apply_multipart_options(job.render_spec, part.bytes(), parsed.family, resolver);
            } else if (!part.filename.empty()) {
                apply_multipart_upload_option(job.render_spec, resolver, part.name, part.bytes(),
                                              part.filename, part.content_type, parsed.family);
            } else if (const engine::OptionDef* def =
                           cli::find_known_option(normalize_option_key(part.name), parsed.family);
                       def && def->http == engine::HttpMode::upload_only && part.is_binary()) {
                apply_multipart_upload_option(job.render_spec, resolver, part.name, part.bytes(),
                                              {}, part.content_type, parsed.family);
            } else {
                cli::apply_spec_field(job.render_spec, part.name, part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
            }
        }
        parsed.standalone_up = validate_http_upscaler_and_prompt(
            job.render_spec, parsed.mspec, parsed.family, has_prompt || !parsed.shots.empty(), true,
            false);
        apply_http_geometry(job.render_spec, parsed.size_val, parsed.width_val, parsed.height_val,
                            parsed.family, resolver);
        parsed.mask_suffix = build_mask_suffix(mask_mods, !parsed.mask_path.empty());
    } else {
        nlohmann::json j = parse_json_object(req.body);
        resolve_json_model(j, remix_model, job.render_spec.model, parsed.family, parsed.mspec);
        if (j.contains("input_reference") && !j["input_reference"].is_null()) {
            const auto& ir = j["input_reference"];
            if (ir.is_string()) {
                job.render_spec.refs.push_back(
                    resolver.resolve_media("input_reference", ir.get<std::string>(), ".png"));
            } else if (ir.is_object()) {
                if (ir.contains("file_id") && !ir["file_id"].is_null()) {
                    throw cli::BadRequest(
                        "Files API 'file_id' is not supported for 'input_reference'; pass 'image_url' or multipart upload",
                        "input_reference", 400, "invalid_value");
                }
                if (!ir.contains("image_url") || !ir["image_url"].is_string()) {
                    throw cli::BadRequest("'input_reference' object requires string 'image_url'",
                                          "input_reference", 400, "invalid_value");
                }
                job.render_spec.refs.push_back(resolver.resolve_media(
                    "input_reference", ir["image_url"].get<std::string>(), ".png"));
            } else {
                throw cli::BadRequest("'input_reference' must be a string or object",
                                      "input_reference");
            }
            j.erase("input_reference");
        }
        if (j.contains("shots") && !j["shots"].is_null()) {
            parsed.shots =
                cli::parse_shots_array(j["shots"], cli::SpecMode::http_upload, parsed.family,
                                       &resolver);
            j.erase("shots");
        }
        if (j.contains("preview") && !j["preview"].is_null()) {
            const auto& pv = j["preview"];
            if (pv.is_boolean()) {
                job.render_spec.preview = pv.get<bool>() ? "on" : "off";
            } else if (pv.is_string()) {
                job.render_spec.preview = cli::validate_http_preview(pv.get<std::string>());
            } else {
                throw cli::BadRequest("'preview' must be a boolean or string", "preview");
            }
            parsed.has_preview = true;
            j.erase("preview");
        }
        extract_typed_refs_and_inpaint_mask(j, job.render_spec, resolver, parsed.mask_path,
                                            parsed.mask_suffix);
        extract_json_geometry(j, parsed.size_val, parsed.width_val, parsed.height_val);
        cli::parse_spec_json(j, job.render_spec, cli::SpecMode::http_upload, parsed.family,
                             &resolver, false);
        parsed.standalone_up = validate_http_upscaler_and_prompt(
            job.render_spec, parsed.mspec, parsed.family,
            !job.render_spec.prompt.empty() || !parsed.shots.empty(), true, true);
        apply_http_geometry(job.render_spec, parsed.size_val, parsed.width_val, parsed.height_val,
                            parsed.family, resolver);
    }

    if (!remix_from.empty()) {
        if (!parsed.size_val && !parsed.width_val && !parsed.height_val &&
            !cli::has_option_key(job.render_spec.options, "megapixels")) {
            if (!remix_size.empty()) {
                cli::apply_spec_field(job.render_spec, "size", remix_size,
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
            } else {
                job.render_spec.width = remix_width;
                job.render_spec.height = remix_height;
            }
        }
        if (job.render_spec.frames == 0 && !job.render_spec.seconds) {
            job.render_spec.frames = remix_frames;
            job.render_spec.seconds = remix_seconds;
        }
        if (!parsed.has_preview && !remix_preview.empty()) {
            job.render_spec.preview = remix_preview;
        }
    }

    wire_mask(job.render_spec, parsed.mask_path, temps, parsed.family, parsed.mask_suffix, false);

    const std::string def_model = router_.default_model();
    if (!parsed.standalone_up && parsed.mspec && !parsed.mspec->supports_video) {
        throw cli::BadRequest("model '" +
                                  (job.render_spec.model.empty() ? def_model
                                                                 : job.render_spec.model) +
                                  "' does not support video",
                              "model");
    }

    const double default_fps = (parsed.mspec && parsed.mspec->default_fps > 0.f)
                                   ? static_cast<double>(parsed.mspec->default_fps)
                                   : k_default_video_fps;
    const double fps = cli::effective_video_fps(job.render_spec, default_fps);
    job.fps = fps;
    if (job.render_spec.frames == 0 && job.render_spec.seconds) {
        job.render_spec.frames = cli::resolve_frames_for_fps(job.render_spec, fps);
    }
    cli::validate_spec_geometry(job.render_spec);
    preflight_validate_spec(job.render_spec, parsed.family, parsed.mspec);

    if (!parsed.shots.empty()) {
        if (!remix_from.empty()) {
            throw cli::BadRequest("shots cannot be combined with remix", "shots");
        }
        if (!job.render_spec.prompt.empty()) {
            throw cli::BadRequest("shots cannot be combined with prompt", "shots");
        }
        engine::ModelSpec standalone_spec{};
        standalone_spec.is_upscaler = true;
        const engine::ModelSpec* eff_sp =
            parsed.mspec ? &*parsed.mspec : (parsed.standalone_up ? &standalone_spec : nullptr);
        cli::validate_shots_upfront(job.render_spec, cli::parse_refs(job.render_spec.refs),
                                    parsed.shots, cli::SpecMode::http_upload, parsed.family,
                                    eff_sp);
        job.shots = std::move(parsed.shots);
        job.family = parsed.family;
    }

    if (!remix_from.empty()) {
        job.render_spec.refs.insert(job.render_spec.refs.begin(), remix_source_path);
    }

    job.id = next_id("vid");
    job.model = job.render_spec.model.empty() ? def_model : job.render_spec.model;
    job.prompt =
        (!job.shots.empty() && job.render_spec.prompt.empty()) ? job.shots[0].spec.prompt
                                                               : job.render_spec.prompt;
    job.size_label = !job.render_spec.size.empty()
                         ? job.render_spec.size
                         : (job.render_spec.width > 0
                                ? std::to_string(job.render_spec.width) + "x" +
                                      std::to_string(job.render_spec.height)
                                : std::string(k_default_video_size));
    if (!job.shots.empty()) {
        int total_frames = 0;
        for (const cli::ShotEntry& sh : job.shots) {
            const int sf = cli::resolve_frames_for_fps(sh.spec, job.fps);
            total_frames += sf > 0 ? sf : cli::resolve_frames_for_fps(job.render_spec, job.fps);
        }
        job.frames = total_frames;
        job.seconds = total_frames > 0 ? (static_cast<double>(total_frames) / job.fps)
                                       : k_default_video_seconds;
    } else {
        job.frames = job.render_spec.frames;
        job.seconds = job.render_spec.seconds
                          ? *job.render_spec.seconds
                          : (job.frames > 0 ? (static_cast<double>(job.frames) / job.fps)
                                            : k_default_video_seconds);
    }
    job.output_path = work_dir_ / parse::path_from_utf8(job.id + ".mp4");
    job.render_spec.out = parse::utf8_from_path(job.output_path);
    for (fs::path& p : temps.paths) job.temp_files.push(std::move(p));
    temps.paths.clear();

    const std::optional<JobSnapshot> queued = router_.enqueue_video(std::move(job));
    if (!queued.has_value()) {
        metrics_.record_rejection(RejectReason::queue_full);
        finish_async(req, handle, route_id,
                     fail(503, "video job queue is full", {{"Retry-After", "5"}},
                          "service_unavailable"),
                     req_id, t0);
        return;
    }
    finish_async(req, handle, route_id, json_response(202, format_video_job_json(*queued)), req_id,
                 t0);
}

void Server::on_videos_decode(const HttpRequest& req, AsyncResponseHandle handle,
                              std::string_view req_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, RouteId::videos_decode, req_id, t0);
    if (!pin) return;

    if (!router_.backend().decode_latents) {
        finish_async(req, handle, RouteId::videos_decode,
                     fail(501, "latent decode backend is not configured", {}, "not_implemented"),
                     req_id, t0);
        return;
    }

    cli::ScopedTempFiles temps;
    engine::DecodeBuild build;
    build.video_encode = router_.backend().default_video_encode;
    std::vector<bool> explicit_overlap;
    std::optional<int> default_overlap;
    std::optional<std::vector<std::optional<int>>> overlaps_array;
    std::string out_ext = ".mp4";
    bool has_output_format = false;
    bool has_segments_field = false;
    bool has_latents_field = false;
    std::optional<double> req_fps;

    if (is_multipart_request(req)) {
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) throw ServeError(mp.status, mp.error);

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (norm == "segments" || norm == "segments[]" || norm == "segment" ||
                norm == "latents" || norm == "latents[]" || norm == "latent") {
                const bool is_lat_alias = (norm == "latents" || norm == "latents[]" || norm == "latent");
                if (is_lat_alias) has_latents_field = true;
                else has_segments_field = true;
                if (has_segments_field && has_latents_field) {
                    throw cli::BadRequest("pass either 'segments' or 'latents', not both",
                                          "segments");
                }
                if (build.inputs.size() >= k_max_decode_segments) {
                    throw cli::BadRequest(
                        std::format("at most {} latent segments are supported",
                                    k_max_decode_segments),
                        "segments");
                }
                const std::size_t idx = build.inputs.size();
                if (part.is_binary() || !part.filename.empty()) {
                    engine::DecodeLatentInput in;
                    in.path = parse::path_from_utf8(
                        materialize_latent_bytes(work_dir_, temps, seq_, part.bytes()));
                    build.inputs.push_back(std::move(in));
                    explicit_overlap.push_back(false);
                } else {
                    bool has_exp = false;
                    build.inputs.push_back(resolve_latent_string(
                        part.bytes(), idx, config_.allow_local_paths, work_dir_, temps, seq_,
                        has_exp));
                    explicit_overlap.push_back(has_exp);
                }
            } else if (norm == "output_format" || norm == "format") {
                if (has_output_format) {
                    throw cli::BadRequest("duplicate 'output_format' / 'format' parameter",
                                          "output_format");
                }
                has_output_format = true;
                out_ext = normalize_decode_output_format(part.bytes());
            } else if (norm == "overlap") {
                if (default_overlap.has_value()) {
                    throw cli::BadRequest("duplicate 'overlap' parameter", "overlap");
                }
                default_overlap = parse_decode_overlap_string(part.bytes(), "overlap");
            } else if (norm == "overlaps") {
                if (overlaps_array.has_value()) {
                    throw cli::BadRequest("duplicate 'overlaps' parameter", "overlaps");
                }
                nlohmann::json arr;
                try {
                    arr = parse::json_checked(part.bytes());
                } catch (const std::exception& e) {
                    throw cli::BadRequest(std::string("invalid JSON in 'overlaps': ") + e.what(),
                                          "overlaps");
                }
                std::vector<std::optional<int>> parsed_ov;
                parse_decode_overlaps_array(arr, parsed_ov);
                overlaps_array = std::move(parsed_ov);
            } else if (norm == "fps") {
                if (req_fps.has_value()) {
                    throw cli::BadRequest("duplicate 'fps' parameter", "fps");
                }
                req_fps = parse_decode_fps_string(part.bytes());
            } else if (norm == "crf") {
                build.video_encode.crf = parse_int_range(part.bytes(), "crf", 0, 51);
            } else if (norm == "pix_fmt") {
                build.video_encode.pix_fmt = std::string(parse::trim(part.bytes()));
            } else if (norm == "video_codec") {
                build.video_encode.codec = std::string(parse::trim(part.bytes()));
            } else if (norm == "video_preset") {
                build.video_encode.preset = std::string(parse::trim(part.bytes()));
            } else if (norm == "options" || norm == "options[]") {
                apply_decode_multipart_options(part.bytes(), req_fps);
            } else {
                throw cli::BadRequest("unknown parameter '" + part.name + "'", part.name, 400,
                                      "unknown_parameter");
            }
        }
    } else {
        nlohmann::json j = parse_json_object(req.body);
        for (const auto& [k, v] : j.items()) {
            if (k == "segments" || k == "latents") {
                if (v.is_null()) continue;
                if (k == "latents") has_latents_field = true;
                else has_segments_field = true;
                if (has_segments_field && has_latents_field) {
                    throw cli::BadRequest("pass either 'segments' or 'latents', not both",
                                          "segments");
                }
                if (!v.is_array()) {
                    throw cli::BadRequest("'" + k + "' must be an array", k);
                }
                if (v.size() > k_max_decode_segments) {
                    throw cli::BadRequest(
                        std::format("at most {} latent segments are supported, got {}",
                                    k_max_decode_segments, v.size()),
                        k);
                }
                build.inputs.reserve(v.size());
                explicit_overlap.reserve(v.size());
                for (std::size_t idx = 0; idx < v.size(); ++idx) {
                    const auto& item = v[idx];
                    if (item.is_string()) {
                        bool has_exp = false;
                        build.inputs.push_back(resolve_latent_string(
                            item.get<std::string>(), idx, config_.allow_local_paths, work_dir_,
                            temps, seq_, has_exp));
                        explicit_overlap.push_back(has_exp);
                    } else if (item.is_object()) {
                        for (const auto& [ik, _] : item.items()) {
                            if (ik != "data" && ik != "overlap" && ik != "filename") {
                                throw cli::BadRequest(
                                    "unknown field '" + ik + "' in segment object", k, 400,
                                    "unknown_parameter");
                            }
                        }
                        if (!item.contains("data") || !item["data"].is_string()) {
                            throw cli::BadRequest("segment object requires string 'data'", k);
                        }
                        if (item.contains("filename") && !item["filename"].is_null() &&
                            !item["filename"].is_string()) {
                            throw cli::BadRequest("'filename' in segment object must be a string",
                                                  k);
                        }
                        bool has_exp = false;
                        engine::DecodeLatentInput in = resolve_latent_string(
                            item["data"].get<std::string>(), idx, config_.allow_local_paths,
                            work_dir_, temps, seq_, has_exp);
                        if (item.contains("overlap") && !item["overlap"].is_null()) {
                            if (idx == 0) {
                                throw cli::BadRequest(
                                    "overlap is not allowed on the first segment", "overlap");
                            }
                            if (has_exp) {
                                throw cli::BadRequest(
                                    "duplicate overlap specified on segment object", "overlap");
                            }
                            has_exp = true;
                            in.overlap_frames = parse_decode_overlap_json(item["overlap"], "overlap");
                        }
                        build.inputs.push_back(std::move(in));
                        explicit_overlap.push_back(has_exp);
                    } else {
                        throw cli::BadRequest(
                            "'" + k + "' entries must be strings or objects", k);
                    }
                }
            } else if (k == "output_format" || k == "format") {
                if (v.is_null()) continue;
                if (has_output_format) {
                    throw cli::BadRequest("duplicate 'output_format' / 'format' parameter",
                                          "output_format");
                }
                if (!v.is_string()) {
                    throw cli::BadRequest("'" + k + "' must be a string", k);
                }
                has_output_format = true;
                out_ext = normalize_decode_output_format(v.get<std::string>());
            } else if (k == "overlap") {
                if (v.is_null()) continue;
                default_overlap = parse_decode_overlap_json(v, "overlap");
            } else if (k == "overlaps") {
                if (v.is_null()) continue;
                std::vector<std::optional<int>> parsed_ov;
                parse_decode_overlaps_array(v, parsed_ov);
                overlaps_array = std::move(parsed_ov);
            } else if (k == "fps") {
                if (v.is_null()) continue;
                if (req_fps.has_value()) {
                    throw cli::BadRequest("duplicate 'fps' parameter", "fps");
                }
                req_fps = parse_decode_fps_json(v);
            } else if (k == "crf") {
                if (v.is_null()) continue;
                build.video_encode.crf = parse_json_int_range(v, "crf", 0, 51);
            } else if (k == "pix_fmt") {
                if (v.is_null()) continue;
                if (!v.is_string()) {
                    throw cli::BadRequest("'pix_fmt' must be a string", "pix_fmt");
                }
                build.video_encode.pix_fmt = std::string(parse::trim(v.get<std::string>()));
            } else if (k == "video_codec") {
                if (v.is_null()) continue;
                if (!v.is_string()) {
                    throw cli::BadRequest("'video_codec' must be a string", "video_codec");
                }
                build.video_encode.codec = std::string(parse::trim(v.get<std::string>()));
            } else if (k == "video_preset") {
                if (v.is_null()) continue;
                if (!v.is_string()) {
                    throw cli::BadRequest("'video_preset' must be a string", "video_preset");
                }
                build.video_encode.preset = std::string(parse::trim(v.get<std::string>()));
            } else if (k == "options") {
                if (v.is_null()) continue;
                if (!v.is_array()) {
                    throw cli::BadRequest("'options' must be an array of strings", "options");
                }
                for (const auto& item : v) {
                    if (!item.is_string()) {
                        throw cli::BadRequest("'options' entries must be strings", "options");
                    }
                    apply_decode_option_pair(item.get<std::string>(), req_fps);
                }
            } else {
                throw cli::BadRequest("unknown parameter '" + k + "'", k, 400,
                                      "unknown_parameter");
            }
        }
    }

    if (build.inputs.empty()) {
        throw cli::BadRequest("missing required 'segments' (at least one latent .safetensors input)",
                              "segments");
    }
    if (overlaps_array.has_value()) {
        if (overlaps_array->size() != build.inputs.size()) {
            throw cli::BadRequest(
                std::format("'overlaps' length ({}) must match 'segments' length ({})",
                            overlaps_array->size(), build.inputs.size()),
                "overlaps");
        }
        for (std::size_t idx = 1; idx < build.inputs.size(); ++idx) {
            if (!(*overlaps_array)[idx].has_value()) continue;
            if (explicit_overlap[idx]) {
                throw cli::BadRequest(
                    "pass per-segment overlap via either 'overlaps' or segment object/modifier, not both",
                    "overlaps");
            }
            explicit_overlap[idx] = true;
            build.inputs[idx].overlap_frames = *(*overlaps_array)[idx];
        }
    }
    if (default_overlap.has_value() && *default_overlap >= 0) {
        for (std::size_t idx = 1; idx < build.inputs.size(); ++idx) {
            if (!explicit_overlap[idx]) build.inputs[idx].overlap_frames = *default_overlap;
        }
    }

    try {
        engine::validate_video_encode(build.video_encode);
    } catch (const std::exception& e) {
        throw cli::BadRequest(e.what(), "video_encode");
    }

    std::string family_name;
    const serve::RenderBackend::DecodeFamilyCaps fam_caps =
        probe_and_validate_latent_segments(build.inputs, router_.backend(), family_name);
    if (req_fps.has_value()) {
        if (fam_caps.allowed_fps.empty()) {
            throw cli::BadRequest(
                std::format("'fps' is not supported for '{}' latent decode", family_name), "fps");
        }
        const bool fps_ok = std::any_of(fam_caps.allowed_fps.begin(), fam_caps.allowed_fps.end(),
                                        [&](double a) { return std::abs(*req_fps - a) < 1e-6; });
        if (!fps_ok) {
            std::string allowed_list;
            for (std::size_t fi = 0; fi < fam_caps.allowed_fps.size(); ++fi) {
                if (fi > 0) allowed_list += ", ";
                allowed_list += std::format("{:g}", fam_caps.allowed_fps[fi]);
            }
            throw cli::BadRequest(
                std::format("'fps' must be one of [{}] for '{}' latent decode", allowed_list,
                            family_name),
                "fps");
        }
        build.options.push_back("fps=" + std::format("{:g}", *req_fps));
    }

    JobSpec job;
    job.id = next_id("vid");
    job.model = router_.default_model();
    job.fps = req_fps.value_or(fam_caps.default_fps > 0.0 ? fam_caps.default_fps : k_default_video_fps);
    job.seconds = 0.0;
    job.output_path = work_dir_ / parse::path_from_utf8(job.id + out_ext);
    build.output = job.output_path;
    job.decode_build = std::move(build);
    for (fs::path& p : temps.paths) job.temp_files.push(std::move(p));
    temps.paths.clear();

    const std::optional<JobSnapshot> queued = router_.enqueue_video(std::move(job));
    if (!queued.has_value()) {
        metrics_.record_rejection(RejectReason::queue_full);
        finish_async(req, handle, RouteId::videos_decode,
                     fail(503, "video job queue is full", {{"Retry-After", "5"}},
                          "service_unavailable"),
                     req_id, t0);
        return;
    }
    finish_async(req, handle, RouteId::videos_decode,
                 json_response(202, format_video_job_json(*queued)), req_id, t0);
}

HttpResponse Server::on_videos_list(const HttpRequest& req) {
    int limit = 20;
    if (const auto raw_limit = query_param(req.query, "limit")) {
        limit = parse_int_range(*raw_limit, "limit", 1, 100);
    }
    const std::string after = query_param(req.query, "after").value_or(std::string{});
    const std::string order =
        parse::ascii_lower(query_param(req.query, "order").value_or(std::string("desc")));
    if (order != "asc" && order != "desc") {
        throw cli::BadRequest("'order' must be asc or desc", "order");
    }

    const JobListPage page = jobs_.list(static_cast<std::size_t>(limit), after, order == "asc");
    nlohmann::json data = nlohmann::json::array();
    for (const JobSnapshot& snap : page.items) {
        data.push_back(format_video_job_json(snap));
    }
    return json_response(200,
                         {{"object", "list"},
                          {"data", std::move(data)},
                          {"first_id", page.first_id ? nlohmann::json(*page.first_id)
                                                     : nlohmann::json(nullptr)},
                          {"last_id", page.last_id ? nlohmann::json(*page.last_id)
                                                   : nlohmann::json(nullptr)},
                          {"has_more", page.has_more}});
}

HttpResponse Server::on_videos_get(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    std::vector<std::pair<std::string, std::string>> headers;
    if (snap->status == JobStatus::queued || snap->status == JobStatus::in_progress) {
        headers.emplace_back("openai-poll-after-ms", "1000");
    }
    return json_response(200, format_video_job_json(*snap), std::move(headers));
}

void Server::on_videos_content(const HttpRequest& req, std::string_view video_id,
                               AsyncResponseHandle handle, std::string_view req_id,
                               Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    std::string req_variant;
    if (const auto variant = query_param(req.query, "variant")) {
        req_variant = parse::ascii_lower(*variant);
        if (!req_variant.empty() && req_variant != "video") {
            throw cli::BadRequest("unsupported variant '" + req_variant + "'", "variant");
        }
    }

    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    if (snap->status == JobStatus::failed || snap->status == JobStatus::cancelled) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(400, "video job failed; no content available", {}, "video_failed", "id"),
                     req_id, t0);
        return;
    }
    if (snap->status != JobStatus::completed) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(409, "video job is not completed yet", {{"x-should-retry", "false"}},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }

    ArtifactPin pin = jobs_.pin_artifact(video_id);
    if (!pin) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video artifact missing: " + std::string(video_id), {},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }
    std::string ext = artifact_ext_lower(pin.local_path());
    if (ext.empty()) ext = ".mp4";
    if (req_variant == "video" && !is_video_artifact_ext(ext)) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(400, "variant 'video' is not available for artifact format '" + ext + "'",
                          {}, "invalid_value", "variant"),
                     req_id, t0);
        return;
    }
    stream_pinned_file(req, std::move(handle), std::move(pin),
                       content_type_for_artifact_ext(ext), std::string(video_id) + ext, req_id,
                       RouteId::videos_content, t0);
}

HttpResponse Server::on_videos_preview(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    if (is_terminal(snap->status)) {
        return fail(404, "preview is only available while a video job is in_progress", {},
                    "preview_unavailable", "id");
    }
    if (snap->status != JobStatus::in_progress || !snap->preview.png ||
        snap->preview.png->empty()) {
        return fail(404, "no preview frame available yet", {}, "preview_not_ready", "id");
    }

    HttpResponse res;
    res.status = 200;
    res.content_type = "image/png";
    res.body = *snap->preview.png;
    res.set_header("Cache-Control", "no-store");
    res.set_header("X-Tela-Preview-Step", std::to_string(snap->preview.step));
    res.set_header("X-Tela-Preview-Steps", std::to_string(snap->preview.steps));
    res.set_header("X-Tela-Preview-Seq", std::to_string(snap->preview.seq));
    return res;
}

void Server::on_videos_events(const HttpRequest& req, std::string_view video_id,
                              AsyncResponseHandle handle, std::string_view req_id,
                              Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    auto sse_pin = std::make_shared<SseCounterPin>(&active_sse_streams_);
    auto headers = base_headers(req_id);
    const bool attached = VideoSse::attach(
        jobs_, video_id, handle, std::move(headers),
        [sse_pin = std::move(sse_pin)](const JobSnapshot& snap) {
            (void)sse_pin;
            return format_video_sse_event(snap);
        });
    if (!attached) {
        finish_async(req, handle, RouteId::videos_events,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    metrics_.record_request(RouteId::videos_events, 200);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, 200, wall_ms);
}

HttpResponse Server::on_videos_delete(std::string_view video_id) {
    JobSnapshot snap;
    const DeleteResult res = jobs_.erase(video_id, &snap);
    switch (res) {
        case DeleteResult::ok:
            if (snap.status == JobStatus::cancelled) {
                (void)router_.cancel_video_job(video_id);
            }
            return json_response(
                200, {{"id", std::string(video_id)}, {"object", "video.deleted"}, {"deleted", true}});
        case DeleteResult::not_found:
            return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                        "id");
        case DeleteResult::conflict:
            return fail(409, "cannot delete a video job while in_progress",
                        {{"x-should-retry", "false"}}, std::nullopt, "id");
    }
    return fail(500, "unexpected delete result");
}

void Server::on_legacy_render(const HttpRequest& req, AsyncResponseHandle handle,
                              std::string_view req_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    if (!config_.allow_legacy_render) {
        finish_async(req, handle, RouteId::legacy_render,
                     fail(404,
                          "legacy POST /render is disabled (pass --allow-legacy-render to enable)"),
                     req_id, t0);
        return;
    }

    RequestPin pin = admit_or_reject_503(req, handle, RouteId::legacy_render, req_id, t0);
    if (!pin) return;

    warn("serve", "POST /render is deprecated; use /v1/videos or /v1/images/generations");

    try {
        nlohmann::json body = parse_json_object(req.body);
        cli::ScopedTempFiles temps;
        const cli::MediaResolver resolver = make_media_resolver(temps, true);
        LegacyRenderRequest legacy_req;
        const bool require_prompt = !static_cast<bool>(router_.backend().render_legacy);
        cli::parse_spec_json(body, legacy_req.spec, cli::SpecMode::local_fs, nullptr, &resolver,
                             require_prompt);
        if (legacy_req.spec.out.empty()) {
            throw cli::BadRequest("missing required string field 'out'", "out");
        }
        cli::validate_spec_geometry(legacy_req.spec);
        legacy_req.out = legacy_req.spec.out;
        legacy_req.body_json = std::move(body);

        const std::shared_ptr<SyncCancelToken> sync_token = attach_sync_disconnect(handle);
        if (sync_token->is_cancelled()) return;

        const LegacyRenderResult rr = router_.run_sync_legacy(legacy_req, sync_token);
        temps.clear();
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(200,
                                   {{"ok", true},
                                    {"out", rr.out},
                                    {"frames", rr.frames},
                                    {"width", rr.width},
                                    {"height", rr.height},
                                    {"wall_ms", rr.wall_ms},
                                    {"dit_ms", rr.dit_ms},
                                    {"encode_ms", rr.encode_ms},
                                    {"decode_ms", rr.decode_ms},
                                    {"io_ms", rr.io_ms},
                                    {"cache_hit", rr.cache_hit}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const ServeError& e) {
        if (e.status == 499 && handle.is_closed()) return;
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(e.status, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const cli::BadRequest& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(e.status, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const parse::ValidationError& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(400, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const std::exception& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(500, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    }
}

}  // namespace tela::serve
