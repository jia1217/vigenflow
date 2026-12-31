// Load the BF16 tables used by the text encoder and the denoiser.
#include "weights.hpp"

#include "ops/read_data_from_files.hpp"

namespace fs = std::filesystem;

static fs::path make_numbered_file(fs::path const& dir,
                                   char const* prefix,
                                   int idx,
                                   char const* suffix) {
    fs::path path = dir;
    path /= prefix;
    path += std::to_string(idx);
    path += suffix;
    return path;
}

HostWeights load_host_weights(const fs::path& denoising_weights_path) {
    fs::path base_dir = denoising_weights_path / "schnell_bf16_weights_T";
    fs::path base_dir_1 = denoising_weights_path / "schnell_bf16_weights_no_T";
    fs::path manifest = base_dir / "shapes.json";
     //////////////////////////////////////////////////load weight//////////////////////////////////////////////////////////////////
     fs::path w_path_img0 = base_dir / "x_embedder_weight_bf16_u16.bin";
     fs::path bias_path_img0 = base_dir / "x_embedder_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias_img0(3072);
     std::vector<uint16_t> u16_w_img0(64*3072);
     read_data_from_files(w_path_img0.c_str(), u16_w_img0);
     read_data_from_files(bias_path_img0.c_str(), u16_bias_img0);
     //////////////////////////////////////////////////////////////////
     fs::path w_path_t50 = base_dir / "context_embedder_weight_bf16_u16.bin";
     fs::path bias_path_t50 = base_dir / "context_embedder_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias_t50(3072);
     std::vector<uint16_t> u16_w_t50(4096*3072);
     read_data_from_files(w_path_t50.c_str(), u16_w_t50);
     read_data_from_files(bias_path_t50.c_str(), u16_bias_t50);
     int K_size = 3072;
     int N_size = 3072*6;
     /////////////////////////////////////vector weight////////////////////////////////////////////////////
     fs::path w_path_clip_vector = base_dir_1 / "time_text_embed_text_embedder_linear_1_weight_bf16_u16.bin";
     fs::path bias_path_clip_vector = base_dir_1 / "time_text_embed_text_embedder_linear_1_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias_clip_vector(3072);
     std::vector<uint16_t> u16_w_clip_vector(3072*768);
     read_data_from_files(w_path_clip_vector.c_str(), u16_w_clip_vector);
     read_data_from_files(bias_path_clip_vector.c_str(), u16_bias_clip_vector);
     fs::path w2_path_clip_vector = base_dir_1 / "time_text_embed_text_embedder_linear_2_weight_bf16_u16.bin";
     fs::path bias2_path_clip_vector = base_dir_1 / "time_text_embed_text_embedder_linear_2_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias2_clip_vector(3072);
     std::vector<uint16_t> u16_w2_clip_vector(3072*3072);
     read_data_from_files(w2_path_clip_vector.c_str(), u16_w2_clip_vector);
     read_data_from_files(bias2_path_clip_vector.c_str(), u16_bias2_clip_vector);

     fs::path w_path_num_vector = base_dir_1 / "time_text_embed_timestep_embedder_linear_1_weight_bf16_u16.bin";
     fs::path bias_path_num_vector = base_dir_1 / "time_text_embed_timestep_embedder_linear_1_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias_num_vector(3072);
     std::vector<uint16_t> u16_w_num_vector(256*3072);
     read_data_from_files(w_path_num_vector.c_str(), u16_w_num_vector);
     read_data_from_files(bias_path_num_vector.c_str(), u16_bias_num_vector);
     fs::path w2_path_num_vector = base_dir_1 / "time_text_embed_timestep_embedder_linear_2_weight_bf16_u16.bin";
     fs::path bias2_path_num_vector = base_dir_1 / "time_text_embed_timestep_embedder_linear_2_bias_bf16_u16.bin";
     std::vector<uint16_t> u16_bias2_num_vector(3072);
     std::vector<uint16_t> u16_w2_num_vector(3072*3072);
     read_data_from_files(w2_path_num_vector.c_str(), u16_w2_num_vector);
     read_data_from_files(bias2_path_num_vector.c_str(), u16_bias2_num_vector);
     /////////////////////////////////////vector weight////////////////////////////////////////////////////
     // Call once at program start:
     constexpr int NUM_LAYERS = 19;
     std::vector<LayerNorm> ln(NUM_LAYERS);
     for(int i = 0; i < NUM_LAYERS; i++){
        ////////////////////////////////////////////////////////modulate weight and bias////////////////////////////////////////////////////
        
         // Modulation weights come from transformer_BFP (worker_mm, mod_bfp_gemm.hpp); only the biases here.
         fs::path bias_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_norm1_context_linear_bias_bf16_u16.bin");
         fs::path bias_path_img = make_numbered_file(base_dir, "transformer_blocks_", i, "_norm1_linear_bias_bf16_u16.bin");
         ln[i].bias.resize(N_size);
         ln[i].bias_img.resize(N_size);
         io::read_data_from_files(bias_path.c_str(),     ln[i].bias,   N_size);
         io::read_data_from_files(bias_path_img.c_str(), ln[i].bias_img, N_size);
         
         //////////////////////////////////////////////////////////////img qkv weights and bias////////////////////////////////////////////////////
         fs::path fweight_img_q_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_q_weight_bf16_u16.bin");
         fs::path fbias_img_q_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_q_bias_bf16_u16.bin");
         fs::path fweight_img_k_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_k_weight_bf16_u16.bin");
         fs::path fbias_img_k_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_k_bias_bf16_u16.bin");
         fs::path fweight_img_v_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_v_weight_bf16_u16.bin");
         fs::path fbias_img_v_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_v_bias_bf16_u16.bin");
         ln[i].u16_fbias_img_q.resize(3072);
         ln[i].u16_fbias_img_k.resize(3072);
         ln[i].u16_fbias_img_v.resize(3072);
         read_data_from_files(fbias_img_q_path.c_str(), ln[i].u16_fbias_img_q);
         read_data_from_files(fbias_img_k_path.c_str(), ln[i].u16_fbias_img_k);
         read_data_from_files(fbias_img_v_path.c_str(), ln[i].u16_fbias_img_v);
       
         /////////////////////////////////////////////////////////img qk rmsa////////////////////////////////////////////////////
         fs::path fscale_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_norm_q_weight_bf16_u16.bin");
         fs::path fscale_path_k = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_norm_k_weight_bf16_u16.bin");
     
         ln[i].u16_scale_q.resize(128);
         ln[i].u16_scale_k.resize(128);
        
         read_data_from_files(fscale_path.c_str(), ln[i].u16_scale_q);
         read_data_from_files(fscale_path_k.c_str(), ln[i].u16_scale_k);
           //////////////////////////////////////////////////////txt qkv weights and bias////////////////////////////////////////////////////
         fs::path fweight_txt_q_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_q_proj_weight_bf16_u16.bin");
         fs::path fbias_txt_q_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_q_proj_bias_bf16_u16.bin");
         fs::path fweight_txt_k_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_k_proj_weight_bf16_u16.bin");
         fs::path fbias_txt_k_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_k_proj_bias_bf16_u16.bin");
         fs::path fweight_txt_v_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_v_proj_weight_bf16_u16.bin");
         fs::path fbias_txt_v_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_add_v_proj_bias_bf16_u16.bin");
         ln[i].u16_fbias_txt_q.resize(3072);
         ln[i].u16_fbias_txt_k.resize(3072);
         ln[i].u16_fbias_txt_v.resize(3072);
         
        
         read_data_from_files(fbias_txt_q_path.c_str(), ln[i].u16_fbias_txt_q);
         read_data_from_files(fbias_txt_k_path.c_str(), ln[i].u16_fbias_txt_k);
         read_data_from_files(fbias_txt_v_path.c_str(), ln[i].u16_fbias_txt_v);
         ////////////////////////////////////////////////////////txt qk rmsa////////////////////////////////////////////////////
         fs::path fscale_path_txt = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_norm_added_q_weight_bf16_u16.bin");
         fs::path fscale_path_k_txt = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_norm_added_k_weight_bf16_u16.bin");
         ln[i].u16_scale_q_txt.resize(128);
         ln[i].u16_scale_k_txt.resize(128);
         read_data_from_files(fscale_path_txt.c_str(), ln[i].u16_scale_q_txt);
         read_data_from_files(fscale_path_k_txt.c_str(), ln[i].u16_scale_k_txt);
         /////////////////////////////////////////////////////////img and txt mm2////////////////////////////////////////////////////////
         fs::path bias_path_img2 = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_out_0_bias_bf16_u16.bin");
         fs::path w_path_img2 = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_out_0_weight_bf16_u16.bin");
         ln[i].u16_bias_img2.resize(3072);
         io::read_data_from_files(bias_path_img2.c_str(), ln[i].u16_bias_img2, 3072);
         fs::path bias_path_txt2 = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_add_out_bias_bf16_u16.bin");
         fs::path w_path_txt2 = make_numbered_file(base_dir, "transformer_blocks_", i, "_attn_to_add_out_weight_bf16_u16.bin");
         ln[i].u16_bias_txt2.resize(3072);
         read_data_from_files(bias_path_txt2.c_str(), ln[i].u16_bias_txt2);
         //////////////////////////////////////////////////////////img mlp weights and bias////////////////////////////////////////////////////////
         fs::path fimg_mlp0_weight_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_net_0_proj_weight_bf16_u16.bin");
         fs::path fimg_mlp0_bias_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_net_0_proj_bias_bf16_u16.bin");
         ln[i].u16_img_mlp0_bias.resize(3072*4);
         read_data_from_files(fimg_mlp0_bias_path.c_str(), ln[i].u16_img_mlp0_bias);
         //////////////////////////////////////////////////////////txt mlp weights and bias////////////////////////////////////////////////////////
         fs::path ftxt_mlp0_weight_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_context_net_0_proj_weight_bf16_u16.bin");
         fs::path ftxt_mlp0_bias_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_context_net_0_proj_bias_bf16_u16.bin");
         ln[i].u16_txt_mlp0_bias.resize(3072*4);
         read_data_from_files(ftxt_mlp0_bias_path.c_str(), ln[i].u16_txt_mlp0_bias);
         /////////////////////////////////////////////////////////img mlp1 weights and bias///////////////////////////////////////////////////////////
         fs::path fimg_mlp1_weight_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_net_2_weight_bf16_u16.bin");
         fs::path fimg_mlp1_bias_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_net_2_bias_bf16_u16.bin");
         ln[i].u16_img_mlp1_bias.resize(3072);
 
         read_data_from_files(fimg_mlp1_bias_path.c_str(), ln[i].u16_img_mlp1_bias);
         fs::path ftxt_mlp1_weight_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_context_net_2_weight_bf16_u16.bin");
         fs::path ftxt_mlp1_bias_path = make_numbered_file(base_dir, "transformer_blocks_", i, "_ff_context_net_2_bias_bf16_u16.bin");
         ln[i].u16_txt_mlp1_bias.resize(3072);
       
         read_data_from_files(ftxt_mlp1_bias_path.c_str(), ln[i].u16_txt_mlp1_bias);
 
     }
 
     constexpr int NUM_DIT = 38;
     std::vector<dit_struct> dn(NUM_DIT);
     for(int i = 0; i < NUM_DIT; i++){
 
         // Modulation weight from transformer_BFP (worker_mm); only the bias here.
         fs::path bias_path_img = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_norm_linear_bias_bf16_u16.bin");
         dn[i].u16_bias_img.resize(3072);
         io::read_data_from_files(bias_path_img.c_str(), dn[i].u16_bias_img, 3072*3);
         fs::path fweight_img_q_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_q_weight_bf16_u16.bin");
         fs::path fbias_img_q_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_q_bias_bf16_u16.bin");
         fs::path fweight_img_k_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_k_weight_bf16_u16.bin");
         fs::path fbias_img_k_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_k_bias_bf16_u16.bin");
         fs::path fweight_img_v_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_v_weight_bf16_u16.bin");
         fs::path fbias_img_v_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_to_v_bias_bf16_u16.bin");
         dn[i].u16_fbias_img_q.resize(3072);
         dn[i].u16_fbias_img_k.resize(3072);
         dn[i].u16_fbias_img_v.resize(3072);
         io::read_data_from_files(fbias_img_q_path.c_str(), dn[i].u16_fbias_img_q, 3072);
         io::read_data_from_files(fbias_img_k_path.c_str(), dn[i].u16_fbias_img_k, 3072);
         io::read_data_from_files(fbias_img_v_path.c_str(), dn[i].u16_fbias_img_v, 3072);
         fs::path fscale_path = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_norm_q_weight_bf16_u16.bin");
         fs::path fscale_path_k = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_attn_norm_k_weight_bf16_u16.bin");
         dn[i].u16_scale_q.resize(128);
         dn[i].u16_scale_k.resize(128);
         io::read_data_from_files(fscale_path.c_str(), dn[i].u16_scale_q, 128);
         io::read_data_from_files(fscale_path_k.c_str(), dn[i].u16_scale_k, 128);
         fs::path bias_path_img2 = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_proj_mlp_bias_bf16_u16.bin");
         fs::path w_path_img2 = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_proj_mlp_weight_bf16_u16.bin");
         dn[i].u16_bias_img2.resize(3072*4);
         io::read_data_from_files(bias_path_img2.c_str(), dn[i].u16_bias_img2, 3072*4);
         fs::path bias_path_concat = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_proj_out_bias_bf16_u16.bin");
         fs::path w_path_concat = make_numbered_file(base_dir, "single_transformer_blocks_", i, "_proj_out_weight_bf16_u16.bin");
         dn[i].u16_bias_concat.resize(3072);
         io::read_data_from_files(bias_path_concat.c_str(), dn[i].u16_bias_concat, 3072);
     }
 
     constexpr int final_num = 1;
     std::vector<dit_struct> fn(final_num);
     // norm_out modulation weight from transformer_BFP (worker_mm); only the bias here.
     fs::path bias_path_img = base_dir / "norm_out_linear_bias_bf16_u16.bin";
     fn[0].u16_bias_img.resize(3072*2);
     io::read_data_from_files(bias_path_img.c_str(),fn[0].u16_bias_img, 3072*2);
     fs::path bias_path_img2 = base_dir / "proj_out_bias_bf16_u16.bin";  //64
     fs::path w_path_img2 = base_dir / "proj_out_weight_bf16_u16.bin";  //4080*64
     fn[0].u16_B_img2.resize(3072*64);
     fn[0].u16_bias_img2.resize(64);
     io::read_data_from_files(w_path_img2.c_str(), fn[0].u16_B_img2, 3072*64);
     io::read_data_from_files(bias_path_img2.c_str(), fn[0].u16_bias_img2, 64);
     ///////////////////////////////////////load_weights end ///////////////////////////////////////////////////

    HostWeights weights;
    weights.u16_bias_img0 = std::move(u16_bias_img0);
    weights.u16_w_img0 = std::move(u16_w_img0);
    weights.u16_bias_t50 = std::move(u16_bias_t50);
    weights.u16_w_t50 = std::move(u16_w_t50);
    weights.u16_bias_clip_vector = std::move(u16_bias_clip_vector);
    weights.u16_w_clip_vector = std::move(u16_w_clip_vector);
    weights.u16_bias2_clip_vector = std::move(u16_bias2_clip_vector);
    weights.u16_w2_clip_vector = std::move(u16_w2_clip_vector);
    weights.u16_bias_num_vector = std::move(u16_bias_num_vector);
    weights.u16_w_num_vector = std::move(u16_w_num_vector);
    weights.u16_bias2_num_vector = std::move(u16_bias2_num_vector);
    weights.u16_w2_num_vector = std::move(u16_w2_num_vector);
    weights.ln = std::move(ln);
    weights.dn = std::move(dn);
    weights.fn = std::move(fn);
    return weights;
}
