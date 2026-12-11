# Krea 2 Turbo examples

Model ID: `krea2-turbo` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery images

1024 × 1024, 8 steps. The prompt is under each image.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/krea2_1.jpg"><img src="../../assets/gallery/krea2_1.jpg" width="100%" alt="A young woman holding a purple bellflower in a sunlit forest"></a><br><sub>写实摄影，一位黑色长发的年轻亚洲女子站在阳光斑驳的森林中，头发自然披散在肩头并编成一条松散的长辫，用紫色发圈固定。她的皮肤白皙，嘴唇微张，笑容甜美，表情温柔。她身穿一袭白色露肩上衣，领口和袖口饰有精致蕾丝花边，胸前系着蝴蝶结，下摆微微收紧露出紫色腰带；脖子上戴着一条金色细链，坠着一枚椭圆形紫色宝石吊坠。她的右手轻轻捏住一朵紫色风铃草，花瓣舒展，花茎细长带有绿色叶片。柔和的金色阳光从左侧树叶间洒落，背景是朦胧的绿色树影与散景光点，整体画面呈现温暖、自然且梦幻的氛围.</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/krea2_2.jpg"><img src="../../assets/gallery/krea2_2.jpg" width="100%" alt="A vintage VISIT KYOTO travel poster"></a><br><sub>A vintage travel poster that says "VISIT KYOTO" in bold retro lettering, a red pagoda framed by cherry blossoms, muted earthy colors</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/krea2_3.jpg"><img src="../../assets/gallery/krea2_3.jpg" width="100%" alt="A red fox sitting in fresh snow at golden hour"></a><br><sub>a red fox sitting in fresh snow, golden hour, photorealistic</sub></td>
  </tr>
</table>

### Beta 4 LoRA styles

Screenshots of the Beta 4 built-in web UI.

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/krea2-melancholy.png"><img src="../../assets/examples/beta4/krea2-melancholy.png" width="100%" alt="VigenFlow UI with Krea 2 Turbo and Melancholy LoRA selected, showing a ballet dancer in a mirrored costume holding two lights"></a><br><sub><b>Melancholy</b><br>1328 × 1936 custom size</sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/krea2-engraved-portraits.png"><img src="../../assets/examples/beta4/krea2-engraved-portraits.png" width="100%" alt="VigenFlow UI with Krea 2 Turbo and Wall Street Journal Style selected, showing three black-and-white engraved portraits"></a><br><sub><b>Wall Street Journal Style</b><br>1152 × 896</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | 1024 × 1024 | – | 8 | 42 | – | 0.22 | – | – | 43.04 | 1.16 | **44.44** | 52.79 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
