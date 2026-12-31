#pragma once
#include <algorithm>
#include <cstring>
#include "runtime/npu_utils.hpp"
namespace runtime_shapes {
// The legacy BF16 boundary kernels have fixed core loops. Keep their arithmetic
// and weight layout, and cover arbitrary logical rows with bounded 4096-row calls.
class RowChunks {
    npu_app app_;size_t rows_,k_,n_,capacity_;buffer<uint16_t>a_,c_;
public:
    npu_sequence* instr_seq;
    RowChunks(npu_app app,size_t rows,size_t k,size_t n,size_t capacity=4096):app_(std::move(app)),rows_(rows),k_(k),n_(n),capacity_(capacity),instr_seq(app_.instr_seq){
        a_=app_.create_bo_buffer<uint16_t>(capacity*k,3);c_=app_.create_bo_buffer<uint16_t>(capacity*n,5);
    }
    template<class T>buffer<T>create_bo_buffer(size_t n,int group){return app_.create_bo_buffer<T>(n,group);}
    template<class A,class B,class C>void operator()(buffer<A>& a,buffer<B>& b,buffer<C>& c){
        if(a.size()<rows_*k_||c.size()<rows_*n_)throw std::runtime_error("Boundary GEMM buffer is too small");
        for(size_t first=0;first<rows_;first+=capacity_){size_t live=std::min(capacity_,rows_-first);
            std::memset(a_.data(),0,a_.size()*2);std::memcpy(a_.data(),a.data()+first*k_,live*k_*2);a_.sync_to_device();
            app_(a_,b,c_);c_.sync_from_device();std::memcpy(c.data()+first*n_,c_.data(),live*n_*2);
        }c.sync_to_device();
    }
};
}
