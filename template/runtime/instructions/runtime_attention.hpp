#pragma once
// Expand one immutable two-slot attention template into a complete transaction.
// Geometry stays fixed: D=128, 8 columns x 4 rows, 48 queries/core. All cores work on one
// head per query group, so up to 32 heads is only the group count and the row strides.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace attention_runtime {
class Template {
    static constexpr uint32_t kv_marker=0x4F514954, valid_marker=0x4F514B45, group_marker=0x4F514752;
    struct Op { size_t begin,end; uint32_t code; };
    struct Patch { size_t word; uint32_t arg; size_t col; };
    std::vector<uint32_t> prefix_,groups_[2],wait_;
    std::vector<std::array<size_t,3>> rtp_;
    std::vector<Patch> patches_[2],strides_[2];
    size_t kv_length_[2]{},group_ops_[2]{};
    static void require(bool value,const char* why){if(!value)throw std::invalid_argument(std::string("runtime attention: ")+why);}
    static std::vector<Op> parse(const std::vector<uint32_t>& w){
        require(w.size()>=4&&w.size()<=UINT32_MAX/4&&w[3]==w.size()*4,"invalid transaction length");
        require(w[0]==0x06040100&&w[1]==0x108,"expected NPU2 v0.1 transaction");
        std::vector<Op> ops;
        for(size_t p=4;p<w.size();){
            size_t n=0,s=0;
            switch(w[p]){
            case 0:n=6;s=5;break;case 1:n=12;s=3;break;case 3:n=7;s=6;break;
            case 128:n=4;s=1;break;case 129:n=12;s=1;break;
            default:require(false,"unsupported opcode");
            }
            require(n<=w.size()-p&&w[p+s]==n*4,"invalid operation length");
            ops.push_back({p,p+n,w[p]});p+=n;
        }
        require(ops.size()==w[2],"operation count mismatch");return ops;
    }
public:
    struct Shape {
        uint32_t query_tokens,kv_tokens,query_rows,kv_rows,kv_capacity,phases,groups,heads;
        uint64_t query_bytes()const{return uint64_t(query_rows)*heads*144;}
        uint64_t kv_bytes()const{return uint64_t(kv_capacity)*heads*288;}
        uint64_t output_bytes()const{return uint64_t(query_rows)*heads*256;}
    };
    static Shape shape(size_t q,size_t kv,size_t capacity=0,uint32_t heads=32){
        require(q>0&&kv>0&&q<=UINT32_MAX&&kv<=UINT32_MAX,"positive 32-bit token lengths required");
        require(heads>0&&heads<=48,"1 to 48 heads supported");
        const uint64_t phases=(uint64_t(q)+1535)/1536,kv_rows=(uint64_t(kv)+127)/128*128;
        if(!capacity)capacity=kv_rows;
        require(capacity%128==0&&capacity>=kv_rows&&capacity<=UINT32_MAX,"K/V capacity must cover padded tokens and be a multiple of 128");
        require(phases*1536*heads*256<=UINT32_MAX&&uint64_t(capacity)*heads*288<=UINT32_MAX,"buffer exceeds 32-bit DMA byte range");
        return {uint32_t(q),uint32_t(kv),uint32_t(phases*1536),uint32_t(kv_rows),uint32_t(capacity),uint32_t(phases),uint32_t(phases*heads),heads};
    }
    static std::vector<uint32_t> read_words(const std::string& path){
        std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("Cannot read "+path);
        const auto size=f.tellg();require(size>=16&&uint64_t(size)<=UINT32_MAX&&size%4==0,"invalid file length");
        std::vector<uint32_t> w(size_t(size)/4);f.seekg(0);
        if(!f.read(reinterpret_cast<char*>(w.data()),size))throw std::runtime_error("Cannot read full template "+path);
        return w;
    }
    explicit Template(const std::string& path):Template(read_words(path)){}
    explicit Template(const std::vector<uint32_t>& w){
        const auto ops=parse(w);std::vector<size_t> bd;size_t sync=ops.size();
        for(size_t i=0;i<ops.size();++i){if(ops[i].code==1)bd.push_back(i);if(ops[i].code==128)sync=std::min(sync,i);}
        require(bd.size()==34&&bd[0]==128&&sync<ops.size()&&bd.back()<sync,"expected two 17-BD slots after 32 core RTPs");
        prefix_.assign(w.begin(),w.begin()+ops[bd[0]].begin);
        for(size_t i=0;i<128;i+=4){
            const auto a=ops[i].begin,b=ops[i+1].begin,c=ops[i+2].begin,d=ops[i+3].begin;
            require(ops[i].code==0&&ops[i+1].code==0&&ops[i+2].code==0&&ops[i+3].code==0,"invalid RTP writes");
            require(w[b+2]==w[a+2]+4&&w[c+2]==w[a+2]+8&&w[a+4]==kv_marker&&w[b+4]==valid_marker&&w[c+4]==group_marker&&w[d+4]==1,"missing runtime markers or unsupported RTP layout");
            rtp_.push_back({a+4,b+4,c+4});
        }
        const size_t starts[]={bd[0],bd[17],sync};
        for(size_t slot=0;slot<2;++slot){
            const size_t start=ops[starts[slot]].begin,end=ops[starts[slot+1]].begin;
            groups_[slot].assign(w.begin()+start,w.begin()+end);group_ops_[slot]=starts[slot+1]-starts[slot];
            std::array<size_t,3> counts{};size_t last=0,blocks=0,writes=0,masks=0;
            for(size_t i=starts[slot];i<starts[slot+1];++i){
                const auto p=ops[i].begin;const auto code=ops[i].code;
                if(code==1){last=p;++blocks;}else if(code==0)++writes;else if(code==3)++masks;
                else{
                    require(code==129&&w[p+8]<3&&w[p+9]==0&&w[p+11]==0,"unsupported DDR patch");
                    const uint32_t arg=w[p+8];const size_t col=counts[arg]++;
                    const uint64_t base=arg==0?col*uint64_t(192)*32*144:arg==2?col*uint64_t(192)*32*256:0;
                    const uint64_t step=arg==0?144:arg==2?256:128*288;
                    require(last&&w[last+2]+4==w[p+6]&&w[last+5]==w[p+10]&&w[p+10]==base+slot*step,"unexpected buffer offset or BD patch");
                    const std::array<uint32_t,8> expected=arg==1?std::array<uint32_t,8>{0x2400,uint32_t(base+slot*step),0,0,0xc0000000,0x2000000,0,0x2000000}:
                        arg==0?std::array<uint32_t,8>{0x1b00,uint32_t(base+slot*step),0,0x2400000,0xcc00047f,0x2000000,0,0x2000000}:
                               std::array<uint32_t,8>{0x3000,uint32_t(base+slot*step),0,0x4000000,0xcc0007ff,0x2000000,0,0x2000000};
                    require(std::equal(expected.begin(),expected.end(),w.begin()+last+4),"unsupported DMA geometry");
                    if(arg==1)kv_length_[slot]=last+4-start;
                    groups_[slot][last+5-start]=0;groups_[slot][p+10-start]=0;
                    patches_[slot].push_back({last+5-start,arg,col});patches_[slot].push_back({p+10-start,arg,col});
                    if(arg!=1)strides_[slot].push_back({last+8-start,arg,col});
                }
            }
            require(counts==std::array<size_t,3>{8,1,8}&&blocks==17&&writes==17&&masks==8,"unexpected DMA slot layout");
        }
        require(ops.size()-sync==16,"expected two eight-channel completion waits");
        for(size_t i=sync;i<ops.size();++i)require(ops[i].code==128,"unexpected trailer");
        wait_.assign(w.begin()+ops[sync].begin,w.begin()+ops[sync+8].begin);
        require(std::equal(wait_.begin(),wait_.end(),w.begin()+ops[sync+8].begin,w.end()),"slots use different completion channels");
    }
    // q/kv are logical lengths. Optional capacity preserves an existing packed
    // per-head K/V stride while executing only ceil(kv/128) iterations.
    std::vector<uint32_t> build(size_t q,size_t kv,size_t capacity=0,uint32_t heads=32)const{
        const auto s=shape(q,kv,capacity,heads);std::vector<uint32_t> out=prefix_;
        const uint64_t expected_size=prefix_.size()+uint64_t(s.groups)*(groups_[0].size()+wait_.size());
        require(expected_size<=UINT32_MAX/4,"instruction stream too large");out.reserve(expected_size);
        for(auto r:rtp_){out[r[0]]=s.kv_rows/128;out[r[1]]=s.kv_tokens;out[r[2]]=s.groups;}
        size_t op_count=128;
        auto issue=[&](size_t group){
            const size_t slot=group%2,head=group/s.phases,phase=group%s.phases,base=out.size();
            out.insert(out.end(),groups_[slot].begin(),groups_[slot].end());
            out[base+kv_length_[slot]]=0x2400*(s.kv_rows/128);
            // Q and output are [query rows][heads][block]: BD stride field, in 4-byte words minus 1.
            for(auto p:strides_[slot])out[base+p.word]=(out[base+p.word]&~uint32_t(0xFFFFF))|(s.heads*(p.arg==0?36:64)-1);
            for(auto p:patches_[slot]){
                const uint64_t block=p.arg==0?144:256;
                const uint64_t offset=p.arg==1?uint64_t(head)*s.kv_capacity*288:
                    (p.col*uint64_t(192)+uint64_t(phase)*1536)*s.heads*block+head*block;
                out[base+p.word]+=uint32_t(offset);
            }
            op_count+=group_ops_[slot];
        };
        issue(0);issue(1);
        for(size_t group=0;group<s.groups;++group){
            out.insert(out.end(),wait_.begin(),wait_.end());op_count+=8;
            if(group+2<s.groups)issue(group+2);
        }
        out[2]=uint32_t(op_count);out[3]=uint32_t(out.size()*4);return out;
    }
};
} // namespace attention_runtime
