// CPU regression checks; no model weights or NPU required.
// From src/server_webui:
// g++ -std=c++17 -O2 -Isrc tests/edit_sizes_test.cpp src/input_image.cpp src/request_parser.cpp \
//   src/server_config.cpp src/lora_list.cpp src/file_utils.cpp -lpng -o /tmp/edit_sizes_test
#include "input_image.hpp"
#include "request_parser.hpp"
#include "server_config.hpp"
#include <png.h>
#include <nlohmann/json.hpp>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <tuple>
#include <vector>
using nlohmann::json;

std::string fixture(int width, int height, bool horizontal) {
    std::vector<unsigned char> rgb(width * height * 3);
    for (int y=0; y<height; ++y) for (int x=0; x<width; ++x) {
        const int position=horizontal?x:y, extent=horizontal?width:height;
        // Colored outer quarters make an incorrect crop immediately visible.
        rgb[(y*width+x)*3+(position<extent/4?0:position>=extent*3/4?2:1)]=255;
    }
    png_image image{}; image.version=PNG_IMAGE_VERSION; image.width=width;
    image.height=height; image.format=PNG_FORMAT_RGB;
    png_alloc_size_t length=0;
    assert(png_image_write_to_memory(&image,nullptr,&length,0,rgb.data(),0,nullptr));
    std::string data(length,'\0');
    assert(png_image_write_to_memory(&image,data.data(),&length,0,rgb.data(),0,nullptr));
    png_image_free(&image); data.resize(length); return data;
}

void crop_check(int src_width, int src_height, bool horizontal, int width, int height) {
    std::string path;
    {
        server::WorkerInputImage input(fixture(src_width,src_height,horizontal),width,height);
        path=input.path();
        png_image image{}; image.version=PNG_IMAGE_VERSION;
        assert(png_image_begin_read_from_file(&image,path.c_str()));
        assert(image.width==width && image.height==height);
        image.format=PNG_FORMAT_RGB;
        std::vector<unsigned char> rgb(PNG_IMAGE_SIZE(image));
        assert(png_image_finish_read(&image,nullptr,rgb.data(),0,nullptr));
        for (int y : {height/4,height/2,height*3/4}) for (int x : {width/4,width/2,width*3/4}) {
            assert(rgb[(y*width+x)*3]==0);
            assert(rgb[(y*width+x)*3+1]==255);
            assert(rgb[(y*width+x)*3+2]==0);
        }
        png_image_free(&image);
    }
    assert(!std::filesystem::exists(path));
}

int main() {
    for (const auto& model : server::config::models) {
        if (!model.edits_image || model.upscales) continue;  // the upscaler is checked below
        json body={{"model",model.id},{"prompt","Change the color."},{"loras","none"}};
        for (const char* size : {"768x1024","1024x768","848x1488","2048x2048","auto"}) {
            body["size"]=size;
            if (model.max_pixels && (std::string(size)=="848x1488" || std::string(size)=="2048x2048")) {
                bool rejected=false;
                try { server::parse_edit_request(body,"image bytes"); }
                catch(const server::BadRequest&) { rejected=true; }
                assert(rejected);
                continue;
            }
            const auto request=server::parse_edit_request(body,"image bytes");
            const auto expected=std::string(size)=="auto"?"1024x1024":size;
            assert(std::to_string(request.params.width)+"x"+std::to_string(request.params.height)==expected);
        }
        body.erase("size");
        assert(server::parse_edit_request(body,"image bytes").params.width==1024);
        for (const char* size : {"16x2048","2048x16","256x2048"}) {
            body["size"]=size;
            bool rejected=false;
            try { server::parse_edit_request(body,"image bytes"); }
            catch(const server::BadRequest&) { rejected=true; }
            assert(rejected==model.is_ideogram());
        }
        for (const json& size : json::array({"0x768","15x768","769x1024","2064x768","768x-16","768X1024","768x1024x16",1024,nullptr})) {
            body["size"]=size; bool rejected=false;
            try { server::parse_edit_request(body,"image bytes"); }
            catch(const server::BadRequest&) { rejected=true; }
            assert(rejected);
        }
    }
    const auto* ideo=server::config::find_model("ideogram-4.6-dev-edit");
    assert(ideo && ideo->native_references && ideo->max_references==10);
    assert(ideo->reference_patch_size==32 && ideo->reference_token_limit==20480);
    const auto generation=server::parse_generation_request(
        R"({"model":"ideogram-4.6-dev","prompt":"A ceramic teapot","size":"256x256"})");
    assert(!generation.params.model->edits_image && generation.params.model->is_ideogram());
    assert(generation.params.steps==12 && generation.params.model->writes_png);
    assert(std::string(generation.params.model->directory)==ideo->directory);
    for (int n : {0,1,10,11}) {
        json body={{"model",ideo->id},{"prompt","Change the color."},{"size","1536x256"},
                   {"image",std::vector<std::string>(n,"YWJj")}};
        bool rejected=false;
        try {
            const auto request=server::parse_edit_request(std::string("application/json"),body.dump());
            assert(request.images.size()==size_t(n) && request.params.steps==12);
        } catch(const server::BadRequest&) { rejected=true; }
        assert(rejected==(n==0 || n>10));
    }
    for (const auto& model : server::config::models) {  // The upscaler takes square sizes only.
        if (!model.upscales) continue;
        json body={{"model",model.id},{"size","1536x1536"}};
        assert(server::parse_edit_request(body,"image bytes").params.width==1536);
        body["size"]="1024x768"; bool rejected=false;
        try { server::parse_edit_request(body,"image bytes"); }
        catch(const server::BadRequest&) { rejected=true; }
        assert(rejected);
    }
    {  // Preview frames: only with "stream": true; partial_images spreads at most N frames over the steps.
        auto* model=server::config::find_model("ideogram-4.6-dev");
        model->supports_preview=true;
        auto parse=[](const json& body) { return server::parse_generation_request(body.dump()); };
        json body={{"model","ideogram-4.6-dev"},{"prompt","a cat"},{"steps",12}};
        assert(parse(body).params.preview_interval==0 && !parse(body).stream);
        auto rejects=[&](const json& extra) {
            json b=body; b.update(extra);
            try { parse(b); } catch(const server::BadRequest&) { return true; }
            return false;
        };
        assert(rejects({{"preview",true}}));                      // previews need a stream
        assert(rejects({{"stream",true},{"preview",{{"size",32}}}}));
        assert(rejects({{"stream",true},{"preview",{{"interval",0}}}}));
        assert(rejects({{"stream",true},{"preview",{{"colour",1}}}}));
        assert(rejects({{"stream",true},{"partial_images",-1}}));
        body["stream"]=true;
        assert(parse(body).stream && parse(body).params.preview_interval==0);
        body["preview"]={{"interval",2},{"size",128}};
        auto r=parse(body);
        assert(r.params.preview_interval==2 && r.params.preview_size==128 && r.partial_images==-1);
        body["preview"]="{\"interval\":3}";                       // a multipart form field
        assert(parse(body).params.preview_interval==3);
        body.erase("preview");
        for (const auto& [steps,count,interval] : std::vector<std::tuple<int,int,int>>{{12,3,3},{12,4,3},{4,3,1},{8,1,4},{12,1,6}}) {
            body["steps"]=steps; body["partial_images"]=count;
            r=parse(body);
            assert(r.params.preview_interval==interval && r.partial_images==count);
            assert((steps-1)/interval<=count);                     // never more frames than asked for
        }
        model->supports_preview=false;                            // a model without previews: final image only
        body["steps"]=12; body["preview"]=true;
        assert(parse(body).params.preview_interval==0);
    }
    crop_check(300,600,false,1024,1024); // Existing square behavior.
    crop_check(600,300,true,256,512);   // Landscape source to portrait.
    crop_check(300,600,false,512,256);  // Portrait source to landscape.
    bool rejected=false;
    try { server::WorkerInputImage input("not an image",768,1024); }
    catch(const server::BadRequest&) { rejected=true; }
    assert(rejected);
    std::cout << "PASS: edit dimensions, invalid sizes, defaults, crop pixels, PNG dimensions and temporary-file cleanup, preview fields.\n";
}
