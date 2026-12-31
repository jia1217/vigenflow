#pragma once
#include <algorithm>
#include <cstring>
#include <functional>
#include <filesystem>
#include <nlohmann/json.hpp>
#include "runtime/npu_utils.hpp"
#include "runtime/instructions/runtime_attention.hpp"
#include "runtime/instructions/runtime_rows.hpp"
#include "runtime/ops/rows_app.hpp"
namespace runtime_shapes {
// The FLUX 24-head packing on the shared runtime-token array, run directly on the
// caller's buffers: all cores work on one head per query group, so 24 heads are 24
// of the 32 groups, and the Q and output row strides follow the 24-head layout.
class Attention24 {
    npu_app app_;
    attention_runtime::Template::Shape shape_;
public:
    npu_sequence* instr_seq;
    // heads: query heads in one launch, 1 to 48.
    Attention24(npu_manager& manager,size_t queries,size_t keys,size_t capacity,
                const std::filesystem::path& bundle="build/attention_runtime_files",uint32_t heads=24,
                const std::string& name={})
        :shape_(attention_runtime::Template::shape(queries,keys,capacity,heads)) {
        // The array is the runtime-token program with 32 heads of 128 in xclbins/attention.xclbin; a manifest.json,
        // when the bundle has one, must say the same.
        std::filesystem::path xclbin=bundle/"xclbins/attention.xclbin";
        if(std::ifstream f{bundle/"manifest.json"}){
            nlohmann::json manifest;f>>manifest;
            if(manifest.at("heads")!=32||manifest.at("head_dim")!=128||!manifest.value("runtime_token_template",false))
                throw std::runtime_error("Incompatible attention bundle");
            xclbin=bundle/manifest.at("xclbin").at("path").get<std::string>();
        }
        if(!std::filesystem::is_regular_file(xclbin)||!std::filesystem::is_regular_file(bundle/"insts/attention.bin"))
            throw std::runtime_error("Missing runtime attention bundle: "+bundle.string());
        // The manager keys apps by name: another head count must not share (and
        // overwrite) this one's instruction sequence. A model that runs several token
        // counts gives each a name of its own.
        npu_app_desc d{xclbin.string(),!name.empty()?name:heads==24?std::string("runtime_attention24"):"runtime_attention"+std::to_string(heads)};
        app_=manager.create_app(d);app_.fresh_context_per_run=true;
        app_.instr_seq->from_words(attention_runtime::Template((bundle/"insts/attention.bin").string()).build(queries,keys,capacity,heads));
        instr_seq=app_.instr_seq;instr_seq->sync();
    }
    // The same buffers on a program compiled for exactly this shape.
    Attention24(npu_manager& manager,size_t queries,size_t keys,size_t capacity,const std::string& xclbin,const std::string& insts)
        :shape_(attention_runtime::Template::shape(queries,keys,capacity,24)) {
        npu_app_desc d{xclbin,"compiled_attention24"};
        app_=manager.create_app(d);app_.instr_seq->from_file(insts);
        instr_seq=app_.instr_seq;instr_seq->sync();
    }
    template<typename T>buffer<T> create_bo_buffer(size_t n,int group){return app_.create_bo_buffer<T>(n,group);}
    template<typename T>xrt::run create_run(buffer<uint8_t>& q,buffer<uint8_t>& kv,buffer<T>& out){
        if(q.size()!=shape_.query_bytes()||kv.size()!=shape_.kv_bytes()||out.size()*sizeof(T)!=shape_.output_bytes())
            throw std::runtime_error("Runtime attention buffer size mismatch");
        return app_.create_run(q,kv,out);
    }
    template<typename T>void operator()(buffer<uint8_t>& q,buffer<uint8_t>& kv,buffer<T>& out){
        auto run=create_run(q,kv,out);run.start();
        if(run.wait()!=ERT_CMD_STATE_COMPLETED)throw std::runtime_error("Runtime attention did not complete");
    }
};
inline void validate_image(int h,int w){
    if(h<16||w<16||h>2048||w>2048||h%16||w%16)
        throw std::invalid_argument("Image height and width must each be 16..2048 pixels, in multiples of 16");
}
}
