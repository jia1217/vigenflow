#pragma once
// Reuse the installed NK_AB core program with an arbitrary number of 512-row
// groups. Parse DMA records and core RTP addresses; never replace untyped words.
#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace runtime_rows {
struct Op { size_t at,end; uint32_t code; };
inline std::vector<uint32_t> read(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f)throw std::runtime_error("Cannot read instructions: "+path);
    const auto bytes=f.tellg();
    if(bytes<16||bytes%4)throw std::runtime_error("Invalid binary instructions: "+path);
    std::vector<uint32_t>w(size_t(bytes)/4);f.seekg(0);f.read((char*)w.data(),bytes);
    if(!f)throw std::runtime_error("Short instruction read: "+path);return w;
}
inline std::vector<Op> parse(const std::vector<uint32_t>& w) {
    if(w.size()<4||w[0]!=0x06040100||w[1]!=0x108||w[3]!=w.size()*4)throw std::runtime_error("Unsupported NPU transaction");
    std::vector<Op>out;
    for(size_t p=4;p<w.size();) {
        size_t len=0,field=0;
        switch(w[p]) {case 0:len=6;field=5;break;case 1:len=12;field=3;break;case 3:len=7;field=6;break;case 128:len=4;field=1;break;case 129:len=12;field=1;break;default:throw std::runtime_error("Unsupported NPU opcode");}
        if(len>w.size()-p||w[p+field]!=len*4)throw std::runtime_error("Invalid NPU record");
        out.push_back({p,p+len,w[p]});p+=len;
    }
    if(out.size()!=w[2])throw std::runtime_error("NPU record count mismatch");return out;
}
class Template {
    // Compiled programs keep two descriptor slots live for A, B and C: group i+1
    // is queued while group i runs. Slots alternate; group zero's offsets are stored.
    std::vector<uint32_t>prefix_,group_[2],wait_;
    std::vector<size_t>m_words_;
    struct Patch { size_t word; uint32_t arg; };
    std::vector<Patch>patches_[2];
    size_t prefix_ops_=0,group_ops_[2]={};
    uint64_t k_,n_,out_n_; bool bfp_a_,overlap_last_=false;
    uint64_t step(uint32_t arg)const{return arg==0?512*k_*(bfp_a_?9:16)/8:arg==2?512*out_n_*2:0;}
public:
    Template(const std::string&path,size_t original_m,size_t k,size_t n,bool bfp_a=true,size_t output_n=0)
        :Template(read(path),path,original_m,k,n,bfp_a,output_n) {}
    // From words already in memory (e.g. runtime_kn::rewrite); `path` only names them in errors.
    Template(const std::vector<uint32_t>&w,const std::string&path,size_t original_m,size_t k,size_t n,bool bfp_a=true,size_t output_n=0)
        :k_(k),n_(n),out_n_(output_n?output_n:n),bfp_a_(bfp_a) {
        auto ops=parse(w);std::vector<size_t>bds;size_t first_wait=ops.size();
        for(size_t i=0;i<ops.size();++i){
            if(ops[i].code==1)bds.push_back(i);
            if(ops[i].code==128)first_wait=std::min(first_wait,i);
        }
        if(bds.empty()||first_wait==ops.size())throw std::runtime_error("Missing DMA row group");
        const size_t first=bds[0];
        prefix_.assign(w.begin(),w.begin()+ops[first].at);prefix_ops_=first;
        for(size_t i=0;i+2<first;++i){auto a=ops[i],b=ops[i+1],c=ops[i+2];
            if(a.code==0&&b.code==0&&c.code==0&&w[b.at+2]==w[a.at+2]+4&&w[c.at+2]==w[a.at+2]+8&&
               w[a.at+4]==k/128&&w[b.at+4]==n/1024&&w[c.at+4]==original_m/512)
                m_words_.push_back(c.at+4);
        }
        if(m_words_.size()!=32)throw std::runtime_error("Expected 32 NK_AB M counters in "+path+", found "+std::to_string(m_words_.size()));
        // A file compiled for M=512 holds one group, so it has no second slot.
        const size_t slots=bds.size()>=40&&bds[20]<first_wait?2:1;
        const size_t limits[3]={first,slots==2?bds[20]:first_wait,first_wait};
        for(size_t slot=0;slot<slots;++slot){
            const size_t begin=limits[slot],end=limits[slot+1],start=ops[begin].at;
            group_[slot].assign(w.begin()+start,w.begin()+ops[end].at);group_ops_[slot]=end-begin;
            std::array<size_t,3>counts{};size_t last_bd=0;
            for(size_t i=begin;i<end;++i){const auto p=ops[i].at;
                if(ops[i].code==1)last_bd=p;
                if(ops[i].code==129){const auto arg=w[p+8];if(arg>2||!last_bd||w[p+9]||w[p+11]||w[last_bd+2]+4!=w[p+6]||w[last_bd+5]!=w[p+10])throw std::runtime_error("Unsupported DDR patch");
                    ++counts[arg];
                    const uint32_t base=w[p+10]-uint32_t(slot*step(arg));
                    group_[slot][p+10-start]=base;group_[slot][last_bd+5-start]=base;
                    patches_[slot].push_back({p+10-start,arg});patches_[slot].push_back({last_bd+5-start,arg});}
            }
            if(counts!=std::array<size_t,3>{4,8,8})throw std::runtime_error("Unsupported NK_AB DMA layout");
        }
        for(size_t i=first_wait;i<ops.size()&&wait_.size()<32;++i){if(ops[i].code!=128)throw std::runtime_error("Missing completion waits");wait_.insert(wait_.end(),w.begin()+ops[i].at,w.begin()+ops[i].end);}
        if(wait_.size()!=32)throw std::runtime_error("Expected eight completion waits");
        // Odd group counts end in one of two compiled forms: ... g7 W W g8 W, or
        // ... g7 W g8 W W, which also overlaps the last group. Follow the source.
        size_t trailing=0;while(trailing<ops.size()&&ops[ops.size()-1-trailing].code==128)++trailing;
        overlap_last_=original_m/512%2&&trailing==16;
        if(build(original_m)!=w)throw std::runtime_error("Source does not match the two-slot DMA schedule: "+path);
    }
    std::vector<uint32_t> build(size_t m)const {
        if(!m||m%512)throw std::runtime_error("Runtime M must be a positive multiple of 512");
        if(m>512&&group_[1].empty())throw std::runtime_error("Runtime M above 512 needs instructions compiled for M>=1024 (two DMA slots)");
        if(m/512*step(0)>UINT32_MAX||m/512*step(2)>UINT32_MAX)throw std::runtime_error("Runtime buffers exceed 32-bit addressing");
        auto w=prefix_;for(auto offset:m_words_)w[offset]=m/512;
        size_t count=prefix_ops_;const size_t groups=m/512;
        auto wait=[&]{w.insert(w.end(),wait_.begin(),wait_.end());count+=8;};
        auto issue=[&](size_t i){const size_t slot=i%2;const auto start=w.size();w.insert(w.end(),group_[slot].begin(),group_[slot].end());
            for(auto p:patches_[slot])w[start+p.word]+=uint32_t(i*step(p.arg));
            count+=group_ops_[slot];};
        // Each wait frees the slot that the next group reuses.
        const size_t overlapped=overlap_last_?groups:groups/2*2;
        for(size_t i=0;i<overlapped;++i){issue(i);if(i)wait();}
        if(overlapped)wait();
        if(overlapped<groups){issue(groups-1);wait();}
        w[2]=count;w[3]=w.size()*4;return w;
    }
};
} // namespace runtime_rows
