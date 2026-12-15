#pragma once
// MiniMax H3: no pre-packed repo (its license does not allow us to redistribute the weights). prepare_base.exe
// downloads the official checkpoints and converts them on this computer into the folder the H3 worker reads.
#include <functional>

#include "cli_common.hpp"
#include "hf_download.hpp"

namespace prep {

bool is_minimax_h3(const ModelEntry& m);

// The license summary shown before anything is downloaded.
std::string minimax_h3_license_terms();

// Where people in the US, EU, UK or Korea apply to MiniMax for a license.
std::string minimax_h3_apply_url();

struct H3ConvertOptions {
    fs::path weights_root, cache_dir;
    bool force = false, keep_sources = false;
    std::function<void()> confirm_license;  // throws when the terms are not accepted
};

// Downloads (or reuses) the sources, converts them into <weights_root>/<id> and deletes the downloads.
void convert_minimax_h3(const ModelEntry& m, HfClient& hf, const H3ConvertOptions& opt);

}  // namespace prep
