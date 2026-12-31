#pragma once
// Files a model's worker can also make itself at every load: prepare_base.exe writes them once next to the
// downloaded weights, so the worker reads them as they are. They are not part of the packed repos.
#include "cli_common.hpp"

namespace prep {

// Writes the missing ones into <folder> (the model's weights folder). Never throws: on any problem it says so
// and leaves the folder as it was, and the worker converts at load time as before.
void make_local_files(const ModelEntry& m, const fs::path& folder);

// True for a file make_local_files writes (relative path inside the model folder); --pack leaves them out.
bool is_local_file(const std::string& relative_path);

}  // namespace prep
