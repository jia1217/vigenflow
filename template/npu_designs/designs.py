"""Every NPU program, and which model uses which.

One entry of DESIGNS describes one array: its source, how to compile it, and the files it
provides in a program pack (models/all_npu_files/<model>/). MODELS lists the designs of each
model in the order it runs them.
"""
from dataclasses import dataclass, field

from instructions.shortcut import keep_rows


@dataclass(frozen=True)
class Design:
    array: str            # places the cores and buffers, and moves the data
    kernel: str           # C++ code for one core
    xclbins: tuple        # compiled programs in the pack. Two paths are two copies of one program
    insts: dict           # instruction file in the pack -> settings of the array script
    flags: tuple = ()     # kernel compiler flags
    allocation: str = 'basic-sequential'
    stack_report: bool = True
    peano_release: bool = False           # the released program also came from Peano, so it must match
    rewrite: dict = field(default_factory=dict)  # instruction file -> last change to its bytes


def shapes(folder, *names):
    """Instruction files whose name is the only argument of the array script."""
    return {f'{folder}/insts/{name}.txt': name for name in names}


_ATB_FLAGS = ('-DMM_N_UNROLL=8', '-DMM_K_UNROLL=16', '-DMM_K_UNROLL_INIT=4', '-DMM_ENABLE_INIT=0',
              '-DDIM_M=192', '-DDIM_K=128', '-DDIM_N=96', '-DMM_NOOP=0', '-DMM_PIPE=0', '-DMM_ACC_BFP=1',
              '-mllvm', '-aie-postpipeliner-maxii=120', '-mllvm', '-aie-postpipeliner-maxtry-ii=50')


def atb(xclbin, *variants):
    return Design('gemm/atb_acc_bfp16/array.py', 'gemm/atb_acc_bfp16/mm_bfp.cc',
                  (f'denoising_files/xclbins/{xclbin}.xclbin',),
                  {f'denoising_files/insts/{name}.bin': name for name in variants}, _ATB_FLAGS)


def projection(*names):
    """The input projection array with a run-time number of N groups and M blocks, so one program serves every shape."""
    return Design('denoiser/input_projection/array.py', 'denoiser/input_projection/mm_own.cc',
                  ('denoising_files/xclbins/projection.xclbin',), shapes('denoising_files', *names),
                  ('-O1', '-DVGF_ROUND_ODD'), 'bank-aware')


_QWEN3 = ('mm_nk512_M512_K2560_N4096', 'mm_nk512_M512_K2560_N1024', 'mm_nk512_M512_K4096_N3072',
          'mm_nk512_M512_K2560_N10240', 'mm_nk512_M512_K2560_N10240_silu', 'mm_nk512_M512_K9728_N3072')


def downsample(channels, rows, *flags):
    name = f'stride2_{channels}'
    return Design(f'vae_encoder/downsample_{channels}/array.py', 'vae_encoder/downsample.cc',
                  (f'vae_encoder_runtime_files/xclbins/{name}.xclbin',),
                  {f'vae_encoder_runtime_files/insts/{name}.txt': dict()}, (f'-DROWS={rows}', *flags))


DESIGNS = {
    # ---- Text encoders ----
    # CLIP-L linear layers. K is packed in groups of 256.
    'clip_nk256': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('text_files/xclbins/mm_nk256.xclbin',),
        shapes('text_files', 'mm_nk256_M512_K768_N1024', 'mm_nk256_M512_K768_N3072',
               'mm_nk256_M512_K3072_N1024')),
    # T5-XXL linear layers, and the modulation layers of the denoiser. Two rows of cores.
    't5_bias': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('text_files/xclbins/mm_bias_m128r2.xclbin', 'denoising_files/xclbins/mm_bias_m128r2.xclbin'),
        shapes('text_files', 'mm_bias_m128r2_M256_K4096_N4096', 'mm_bias_m128r2_M256_K4096_N10240',
               'mm_bias_m128r2_M256_K10240_N4096')
        | shapes('denoising_files', 'mm_bias_m128r2_M256_K3072_N6144', 'mm_bias_m128r2_M256_K3072_N9216'),
        flags=('-DVGF_BIAS',)),
    # Qwen3 linear layers of FLUX.2. K is packed in groups of 512. The MLP gate gets its SiLU on the cores.
    'qwen3_nk512': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('text_files/xclbins/mm_nk512.xclbin',),
        shapes('text_files', *_QWEN3)),
    # The same array for Z-Image: its Qwen3 layers, and the Q/K/V, MLP and output layers of its denoiser blocks.
    # The host sets the number of rows of the block layers.
    'z_image_nk512': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('text_files/xclbins/mm_nk512.xclbin', 'denoising_files/xclbins/mm_nk512.xclbin'),
        shapes('text_files', *_QWEN3)
        | shapes('denoising_files', 'mm_nk512_M4608_K4096_N4096', 'mm_nk512_M4608_K4096_N10240',
                 'mm_nk512_M4608_K10240_N4096')),
    # Two-layer MLP for the pooled CLIP vector.
    'mv_clip': Design(
        'text_encoder/embedding_mlps/mv_clip.py', 'text_encoder/embedding_mlps/mvm_b16.cc',
        ('denoising_files/xclbins/mv_clip.xclbin',),
        shapes('denoising_files', 'mvb16_first_clip', 'mvb16_clip'), allocation='bank-aware'),
    # Two-layer MLP for the four timesteps.
    'mv_num': Design(
        'text_encoder/embedding_mlps/mv_num.py', 'text_encoder/embedding_mlps/mvm_b16.cc',
        ('denoising_files/xclbins/mvb16_num.xclbin',),
        shapes('denoising_files', 'mvb16_first_num', 'mvb16_num'), allocation='bank-aware'),

    # ---- Denoiser ----
    # FLUX.1: T5 tokens (MM2) and image tokens (MM3) to 3072 channels.
    # At -O2 this kernel spills 1.4 KB. The array reserves a 1 KB stack.
    'input_projection': Design(
        'denoiser/input_projection/array.py', 'denoiser/input_projection/mm_own.cc',
        ('denoising_files/xclbins/MM2.xclbin', 'denoising_files/xclbins/MM3.xclbin'),
        shapes('denoising_files', 't5_input', 'img_input'), ('-O1',), 'bank-aware'),
    # FLUX.2: timestep MLP, modulation, text tokens and image tokens.
    'projection': projection(
        'proj_M256_K256_N3072', 'proj_M256_K3072_N3072', 'proj_M256_K3072_N6144', 'proj_M256_K3072_N9216',
        'proj_M256_K3072_N18432', 'proj_M512_K7680_N3072', 'proj_M4096_K128_N3072'),
    # Z-Image: timestep MLP, modulation, caption tokens, image tokens and the final projection.
    'z_image_projection': projection(
        'proj_M256_K256_N1024', 'proj_M256_K1024_N512', 'proj_M256_K256_N15360', 'proj_M256_K256_N4096',
        'proj_M512_K2560_N4096', 'proj_M4096_K64_N4096', 'proj_M4096_K3840_N512'),
    # Q/K/V, MLP and output layers of FLUX.1: the 19 double-stream and 38 single-stream blocks.
    'block_gemm': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('denoising_files/xclbins/mm_bias.xclbin',),
        shapes('denoising_files', 'mm_bias_M4608_K3072_N3072', 'mm_bias_M4608_K3072_N12288',
               'mm_bias_M4096_K12288_N3072', 'mm_bias_M4608_K15360_N3072'),
        ('-DVGF_BIAS', '-DVGF_GELU')),
    # Q/K/V, MLP and output layers of FLUX.2 use asymmetric tile buffering (gemm/atb_acc_bfp16/README.md).
    # The host sets the number of rows. The resident array keeps part of B in the memory tiles.
    'atb_resident': atb('atb_resident', 'resident_M4608_K3072_N3072', 'resident_M4608_K3072_N18432'),
    'atb_streamed': atb('atb_streamed', 'streamed_M4608_K12288_N3072'),
    # Attention on heads of 128 channels: 24 in FLUX.1 and FLUX.2, 30 in Z-Image. The host sets the heads and tokens.
    'attention': Design(
        'denoiser/attention/array.py', 'denoiser/attention/atten_bfp.cc',
        ('attention_runtime_files/xclbins/attention.xclbin',),
        {'attention_runtime_files/insts/attention.bin': dict()},
        stack_report=False, peano_release=True),
    # Final projection to the velocity.
    'output_projection': Design(
        'denoiser/output_projection/array.py', 'denoiser/output_projection/mm_own.cc',
        ('denoising_files/xclbins/MM4_new.xclbin',),
        shapes('denoising_files', 'final_fc_new')),

    # ---- VAE encoder, for the reference images of an edit ----
    # Convolutions with stride 2, by channels. The host patches the image size into the instructions.
    'downsample_128': downsample(128, 32, '-DVGF_PACK_BFP'),
    'downsample_256': downsample(256, 16),
    'downsample_512': downsample(512, 32),
    # conv_512 of the decoder for 256 or 512 input channels.
    'conv_512_encoder': Design(
        'vae_decoder/conv_512/array.py', 'vae_decoder/conv_512/mm_own.cc',
        ('vae_encoder_runtime_files/xclbins/fused_512_all_gn_kloop.xclbin',),
        {'vae_encoder_runtime_files/insts/fused_128_512_GN_kloop.txt':
            dict(IMAGE_WIDTH=128, SILU_GN_OFF=1, GN_KLOOP=1)}),

    # ---- VAE decoder ----
    # GroupNorm, SiLU and 3x3 convolution in one pass, by output channels. The host patches
    # the image size into the instructions.
    'conv_512': Design(
        'vae_decoder/conv_512/array.py', 'vae_decoder/conv_512/mm_own.cc',
        ('vae_runtime_files/xclbins/fused_512_all_gn.xclbin',),
        {'vae_runtime_files/insts/fused_128_512_GN.txt':
            dict(IMAGE_WIDTH=128, INPUT_CHANNELS=512, SILU_GN_OFF=1)}),
    'conv_256': Design(
        'vae_decoder/conv_256/array.py', 'vae_decoder/conv_256/mm_own.cc',
        ('vae_runtime_files/xclbins/fused_256_all_gn.xclbin',),
        {'vae_runtime_files/insts/fused_512_256_gn.txt':
            dict(IMAGE_WIDTH=512, INPUT_CHANNELS=256, SILU_GN_OFF=0)}),
    'conv_128': Design(
        'vae_decoder/conv_128/array.py', 'vae_decoder/conv_128/mm_own.cc',
        ('vae_runtime_files/xclbins/fused_128_all_gn.xclbin',),
        {'vae_runtime_files/insts/fused_1024_128_gn.txt':
            dict(GN_INPUT_CHANNELS=128)}),
    # 1x1 shortcut projection and residual add where the channels change.
    'shortcut': Design(
        'vae_decoder/shortcut/array.py', 'vae_decoder/shortcut/mm_own.cc',
        ('vae_runtime_files/xclbins/fused_skip.xclbin',),
        {'vae_runtime_files/insts/skip_256.txt': dict(SKIP_N=256),
         'vae_runtime_files/insts/skip_128.txt': dict(SKIP_N=128)},
        rewrite={'vae_runtime_files/insts/skip_128.txt': keep_rows}),
    # Other 1x1 layers, and the matrix products of the mid-block attention.
    'pointwise': Design(
        'vae_decoder/pointwise/array.py', 'vae_decoder/pointwise/mm_own.cc',
        ('vae_runtime_files/xclbins/pointwise.xclbin',),
        {'vae_runtime_files/insts/m4096_k512_n1024.bin': dict(MM_M=4096, MM_K=512, MM_N=1024)},
        peano_release=True),
}

MODELS = {
    'flux1_schnell': (
        'clip_nk256', 't5_bias', 'mv_clip', 'mv_num',
        'input_projection', 'block_gemm', 'attention', 'output_projection',
        'conv_512', 'conv_256', 'conv_128', 'shortcut', 'pointwise'),
    'flux2_klein_4B': (
        'qwen3_nk512',
        'downsample_128', 'downsample_256', 'downsample_512', 'conv_512_encoder',
        'projection', 'atb_resident', 'atb_streamed', 'attention', 'output_projection',
        'conv_512', 'conv_256', 'conv_128', 'shortcut', 'pointwise'),
    'z_image_turbo': (
        'z_image_nk512', 'z_image_projection', 'attention',
        'conv_512', 'conv_256', 'conv_128', 'shortcut', 'pointwise'),
}
