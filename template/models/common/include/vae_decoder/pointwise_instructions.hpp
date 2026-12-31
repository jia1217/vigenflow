#pragma once
// Runtime M/K/N for the BF16-A / BFP16-B / BF16-C VAE GEMM array.
// Reuse an existing compiler transaction, retaining its core addresses, locks,
// shim allocation and two-slot schedule. Patch only parsed, validated fields.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace vae_matmul_runtime {
class Template {
    struct Op { size_t begin,end; uint32_t code; };
    struct Descriptor { size_t bd,relocation; uint32_t arg,col; };
    std::vector<uint32_t> prefix_,slots_[2],wait_;
    std::vector<std::array<size_t,3>> rtp_;
    std::vector<Descriptor> descriptors_[2];
    std::vector<size_t> a_queues_[2];
    static void require(bool ok,const char* why){
        if(!ok)throw std::invalid_argument(std::string("runtime VAE GEMM: ")+why);
    }
    static uint32_t u32(uint64_t n){require(n<=UINT32_MAX,"32-bit DMA range exceeded");return uint32_t(n);}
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
            require(n<=w.size()-p&&w[p+s]==n*4,"invalid operation size");
            ops.push_back({p,p+n,w[p]});p+=n;
        }
        require(ops.size()==w[2],"operation count mismatch");return ops;
    }
public:
    struct Shape {
        uint32_t m,k,n;
        uint64_t a_bytes()const{return uint64_t(m)*k*2;}
        uint64_t b_bytes()const{return uint64_t(k)*n/8*9;}
        uint64_t c_bytes()const{return uint64_t(m)*n*2;}
    };
    static Shape shape(uint64_t m,uint64_t k,uint64_t n){
        require(m>0&&m<=UINT32_MAX&&m%1024==0,"M must be a positive multiple of 1024");
        require(k>0&&k<=UINT32_MAX&&k%512==0,"K must be a positive multiple of 512");
        require(n>0&&n<=UINT32_MAX&&n%1024==0,"N must be a positive multiple of 1024");
        require(k/2<=(1u<<20),"K stride exceeds the 20-bit shim field");
        // The compiler's outer DMA dimension is limited to 64 before its
        // zero-stride replay is lowered into the queue's wider repeat field.
        require(n/1024<=64,"N exceeds the 64-group outer DMA dimension");
        Shape s{uint32_t(m),uint32_t(k),uint32_t(n)};
        u32(s.a_bytes());u32(s.b_bytes());u32(s.c_bytes());return s;
    }
    static std::vector<uint32_t> read(const std::string& path){
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f)throw std::runtime_error("Cannot read "+path);
        const auto bytes=f.tellg();require(bytes>=16&&uint64_t(bytes)<=UINT32_MAX&&bytes%4==0,"invalid file size");
        std::vector<uint32_t> w(size_t(bytes)/4);f.seekg(0);
        require(bool(f.read(reinterpret_cast<char*>(w.data()),bytes)),"incomplete transaction");return w;
    }
private:
    // Eight NPU2 shim BD words. Lengths/strides are in 32-bit words; DDR
    // relocations and offsets are bytes. K=512 folds A into one linear span;
    // N=1024 removes C's outer dimension (its unused step must be zero).
    static std::array<uint32_t,8> descriptor(const Shape& s,uint32_t arg,uint32_t col,uint32_t group){
        const uint64_t k=s.k,n=s.n;
        if(arg==0)return {u32(64*k),u32((uint64_t(group)*512+col*128)*k*2),0,
            k==512?0u:0x10000000u,k==512?0xc0000000u:uint32_t(0xc8000000u|(k/2-1)),
            k==512?0x02000000u:0x020000ffu,0,0x02000000u};
        if(arg==1)return {u32(k*n/256*9),u32(col*k*n/64*9),0,0,0xc0000000u,0x02000000u,0,0x02000000u};
        return {u32(32*n),u32(uint64_t(group)*512*n*2+col*256),0,0x04000000u,
            uint32_t(0xe0000000u|(n/2-1)),n==1024?0x02000000u:0x020001ffu,0,0x02000000u};
    }
public:
    explicit Template(const std::string& path):Template(read(path)){}
    explicit Template(const std::vector<uint32_t>& words){
        const auto ops=parse(words);std::vector<size_t> bds;size_t sync=ops.size();
        for(size_t i=0;i<ops.size();++i){
            if(ops[i].code==1)bds.push_back(i);
            if(ops[i].code==128)sync=std::min(sync,i);
        }
        require(bds.size()>=40&&bds[0]==128&&bds[20]==196&&sync==264,"expected two 20-BD slots after 32 core RTPs");
        Shape source{};
        for(size_t i=0;i<128;i+=4){
            const size_t a=ops[i].begin,b=ops[i+1].begin,c=ops[i+2].begin,d=ops[i+3].begin;
            require(ops[i].code==0&&ops[i+1].code==0&&ops[i+2].code==0&&ops[i+3].code==0,
                    "expected RTP/lock writes");
            require(words[b+2]==words[a+2]+4&&words[c+2]==words[a+2]+8&&words[d+4]==1,"invalid RTP layout");
            const uint32_t tile=uint32_t((i/4)%8)<<25|uint32_t((i/4)/8+2)<<20;
            require(words[a+2]==(tile|0xf800)&&words[d+2]==(tile|0x1f060),"unexpected core RTP/lock address");
            const auto s=shape(uint64_t(words[c+4])*512,uint64_t(words[a+4])*128,uint64_t(words[b+4])*1024);
            if(!i)source=s;
            require(s.m==source.m&&s.k==source.k&&s.n==source.n,"inconsistent core dimensions");
            rtp_.push_back({a+4,b+4,c+4});
        }
        prefix_.assign(words.begin(),words.begin()+ops[128].begin);
        const size_t starts[]={128,196,264};
        for(size_t slot=0;slot<2;++slot){
            const size_t base=ops[starts[slot]].begin;
            slots_[slot].assign(words.begin()+base,words.begin()+ops[starts[slot+1]].begin);
            std::array<size_t,3> counts{};size_t writes=0,masks=0;
            for(size_t i=starts[slot];i<starts[slot+1];++i){
                const size_t p=ops[i].begin;
                if(ops[i].code==1){
                    require(i+1<starts[slot+1]&&ops[i+1].code==129,"missing DDR relocation");
                    const size_t q=ops[++i].begin;const uint32_t arg=words[q+8],col=(words[p+2]>>25)&7;
                    require(arg<3&&words[q+9]==0&&words[q+11]==0&&words[q+6]==words[p+2]+4,
                            "invalid DDR relocation");
                    require(words[q+10]==words[p+5]&&col==counts[arg]++,"invalid descriptor order/offset");
                    const auto expected=descriptor(source,arg,col,slot);
                    require(std::equal(expected.begin(),expected.end(),words.begin()+p+4),"unsupported DMA geometry");
                    descriptors_[slot].push_back({p-base,q-base,arg,col});
                }else if(ops[i].code==0){
                    ++writes;const uint32_t reg=words[p+2]&0x1ffffff;
                    require(reg==0x1d214||reg==0x1d21c||reg==0x1d204,"unexpected shim queue");
                    if(reg==0x1d214)a_queues_[slot].push_back(p+4-base);
                }else {require(ops[i].code==3,"unexpected DMA slot operation");++masks;}
            }
            require(counts==std::array<size_t,3>{4,8,8}&&writes==20&&masks==8&&a_queues_[slot].size()==4,
                    "unsupported DMA slot layout");
        }
        require(ops.size()>=sync+8,"missing completion waits");
        for(size_t i=sync;i<sync+8;++i)require(ops[i].code==128,"invalid completion wait");
        wait_.assign(words.begin()+ops[sync].begin,words.begin()+ops[sync+7].end);
        // Reject truncated/corrupt later slots too, not just an intact prefix.
        require(build(source.m,source.k,source.n)==words,"source transaction does not match the supported schedule");
    }
    std::vector<uint32_t> build(uint64_t m,uint64_t k,uint64_t n)const{
        const auto s=shape(m,k,n);const size_t groups=s.m/512;
        require(uint64_t(prefix_.size())+uint64_t(groups)*(slots_[0].size()+wait_.size())<=UINT32_MAX/4,
                "instruction stream exceeds 32-bit size");
        std::vector<uint32_t> out=prefix_;out.reserve(prefix_.size()+groups*(slots_[0].size()+wait_.size()));
        for(auto r:rtp_){out[r[0]]=s.k/128;out[r[1]]=s.n/1024;out[r[2]]=groups;}
        auto issue=[&](uint32_t group){
            const size_t slot=group%2,base=out.size();out.insert(out.end(),slots_[slot].begin(),slots_[slot].end());
            for(const auto& p:descriptors_[slot]){
                const auto bd=descriptor(s,p.arg,p.col,group);
                std::copy(bd.begin(),bd.end(),out.begin()+base+p.bd+4);
                out[base+p.relocation+10]=bd[1];
            }
            for(auto p:a_queues_[slot])out[base+p]=(out[base+p]&~0x00ff0000u)|((s.n/1024-1)<<16);
        };
        auto wait=[&]{out.insert(out.end(),wait_.begin(),wait_.end());};
        for(uint32_t pair=0;pair<groups/2;++pair){issue(pair*2);if(pair)wait();issue(pair*2+1);wait();}
        wait();out[2]=u32(128+uint64_t(groups)*76);out[3]=u32(out.size()*4);return out;
    }
};
} // namespace vae_matmul_runtime
