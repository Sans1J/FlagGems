# auto_test.py
import torch
import torch_npu
import pytest
import sys
import io
import re
class SimpleProfiler():
    def __init__(self, path="./profile_result", **kwargs):
        level_id = kwargs.get("level", 1)
        assert(level_id in [0, 1, 2])
        level = getattr(torch_npu.profiler.ProfilerLevel, f"Level{level_id}")
        experimental_config = torch_npu.profiler._ExperimentalConfig(profiler_level=level)
        self.wait = kwargs.get("wait", 0)
        self.warmup = kwargs.get("warmup", 1)
        self.active = kwargs.get("active", 2)
        self.repeat = kwargs.get("repeat", 1)
        self.skip_first = kwargs.get("skip_first", 0)
        with_stack = kwargs.get("with_stack", False)
        record_shapes = kwargs.get("record_shapes", False)
        profile_memory = kwargs.get("profile_memory", False)
        self.profiler = torch_npu.profiler.profile(
            with_stack=with_stack,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            schedule=torch_npu.profiler.schedule(
                wait=self.wait, warmup=self.warmup, active=self.active, repeat=self.repeat),
            experimental_config=experimental_config,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(path)
        )
    def run_profiler(self, fn, *args, **kwargs):
        with self.profiler as prof:
            torch.npu.synchronize()
            for _ in range(self.skip_first+(self.wait+self.warmup+self.active)*self.repeat):
                fn(*args, **kwargs)
                torch.npu.synchronize()
                prof.step()
            torch.npu.synchronize()
if __name__ == "__main__":
    def prof_wrapper(*args):
        pytest.main(*args)
    command = sys.argv[1:]
    mode = 'default'
    if command[0] == 'prof':
        command = command[1:]
        mode = 'p'
    elif command[0] == 'list':
        command = command[1:]
        command.append('--collect-only')
        mode = 'l'
    append_options = ['-rfpP']
    if '-v' not in command:
        append_options.append('-q')
        append_options.append('--tb=no')
        append_options.append('-v')
    command[1:1] = append_options
    if mode == 'p':
        prof = SimpleProfiler()
        prof.run_profiler(prof_wrapper, command)
    elif mode == 'l':
        with io.StringIO() as buffer:
            sys.stdout = buffer
            pytest.main(command)
            output_info = buffer.getvalue()
            sys.stdout = sys.__stdout__
        infos = output_info.split('\n')
        for info in infos:
            match = re.search(r'<Function \S+>', info)
            if match:
                print(match.group().split('<Function ', 1)[-1].rstrip('>'))
    else:
        pytest.main(command)