import shlex,subprocess
from pathlib import Path
line=shlex.split(next(x for x in Path('linkbase.log').read_text().splitlines() if x.startswith('ld.lld ') and ' -o base ' in x and '/base.o' in x))
line[line.index('-o')+1]='nb43'
pos=next(i for i,v in enumerate(line) if v.endswith('/base.o'))
line[pos:pos+1]=["driver.o","cpu_meter.o","ops_angles.o","compact_ops.o","flat_repack.o","flat1.o","flat128.o","--wrap=ggml_compute_forward_flash_attn_ext","--wrap=ggml_gemm_q4_0_4x8_q8_0","--wrap=ggml_backend_buffer_clear","--wrap=ggml_backend_tensor_set","build/common/libllama-common.a","build/common/libllama-common-base.a","build/vendor/cpp-httplib/libcpp-httplib.a","build/src/libllama.a","build/ggml/src/libggml.a","build/ggml/src/libggml-cpu.a","build/ggml/src/libggml-base.a"]
subprocess.run(['./ziglang/zig',*line],check=True)
