#!/bin/bash

# 脚本说明：该脚本根据参数控制，可执行正确性测试和性能测试，将脚本放至与FlagGems相同目录下执行
    # 正确性测试命令为：bash op_test_run.sh tests "abs,add"/"fullop"/"extop"
    # 性能测试命令为：bash op_test_run.sh benchmark "abs,add"/"fullop"/"extop"

# 判断是否传入了参数(算子测试区分功能正确性测试和性能测试两部分，需要传入参数区分测试哪部分)

# 定义正确性测试目录路径
DIR_TESTS="tests"
# 定义性能测试目录路径
DIR_BENCHMARK="benchmark"
# 正确性日志文件
LOG_NAME="result.json"

# 获取传入的参数
param="$1"
input_ops="$2"

OPS=(
    "CrossEntropyLoss"
    "gelu_and_mul"
    "instance_norm"
    "outer"
    "apply_rotary_pos_emb"
    "silu_and_mul"
    "skip_layer_norm"
    "fused_add_rms_norm"
    "abs"
    "add"
    "addmm"
    "all"
    "amax"
    "angle"
    "any"
    "arange"
    "argmax"
    "argmin"
    "scaled_dot_product_attention"
    "batch_norm"
    "bitwise_and"
    "bitwise_not"
    "bitwise_or"
    "bmm"
    "cat"
    "clamp"
    "contiguous"
    # "conv_depthwise2d"
    # "conv1d"
    # "copy"
    "cos"
    "count_nonzero"
    "cumsum"
    "diag"
    "diag_embed"
    "diagonal_backward"
    "div"
    "dot"
    "dropout"
    "elu"
    "embedding"
    "eq"
    "erf"
    "exp"
    "exponential_"
    "fill"
    "flip"
    "full_like"
    "full"
    "gather"
    "ge"
    "gelu"
    "group_norm"
    "gt"
    "hstack"
    "index_select"
    "isclose"
    "isfinite"
    "isinf"
    "isnan"
    "kron"
    "layer_norm"
    "rsub"
    "le"
    "linspace"
    "log_sigmoid"
    "log_softmax"
    "log"
    "logical_and"
    "logical_not"
    "logical_or"
    "logical_xor"
    "lt"
    "masked_fill"
    "max"
    "maximum"
    "mean"
    "min"
    "minimum"
    "mm"
    "mse_loss"
    "mul"
    "multinomial"
    "mv"
    "native_dropout"
    "nan_to_num"
    "ne"
    "neg"
    "NLLLoss"
    "normal"
    "ones_like"
    "ones"
    "pad"
    "polar"
    "pow"
    "prod"
    "rand_like"
    "randn_like"
    "rand"
    "randn"
    "reciprocal"
    "relu"
    "repeat"
    "repeat_interleave"
    "resolve_conj"
    "resolve_neg"
    "rms_norm"
    "rsqrt"
    "select_scatter"
    "sigmoid"
    "silu"
    "sin"
    "slice_scatter"
    "softmax"
    "stack"
    "sub"
    "sum"
    "tanh"
    "threshold"
    "tile"
    "topk"
    "triu"
    "uniform_"
    "upsample_nearest2d"
    "var_mean"
    "vdot"
    "vector_norm"
    "vstack"
    "where"
    "zeros_like"
    "zeros"
#------no passed ops------------
    "weight_norm"
    "conv2d"
    "cummin"
    "index_add"
    "index_put"
    "isin"
    "masked_select"
    "nonzero"
    # "quantile"
    "randperm"
    "scatter"
    # "sort"
    "unique"
    # "upsample_bicubic2d_aa"
    )

GRID_LIMITED_OPS="upsample_bicubic2d_aa|upsample_nearest2d|index_put|pad"

if [[ -n "$input_ops" ]]; then
    OPS=()
    IFS=',' read -ra OPS <<< "$input_ops"  # 按逗号分割为数组
fi
echo "OPS: ${OPS[@]}"

# 根据参数进行不同测试执行
if [ "$param" == "tests" ]; then
    # 进入功能正确性测试目录
    cd "$DIR_TESTS" || { echo "cannot enter $DIR_TESTS"; exit 1; }

    # 循环执行Python脚本，每次替换一个算子
    for op_name in "${OPS[@]}"; do
        echo "running op test: pytest -m $op_name --ref cpu -sv"
        if [[ "$GRID_LIMITED_OPS" =~ "$op_name" ]]; then
            # 开启环境变量处理grid问题
            export TRITON_ALL_BLOCKS_PARALLEL=1
            export ENABLE_UNPUBLISHED_FEATURE=1
        fi
        # 全量用例
        pytest -m $op_name --ref cpu -sv
        # 单用例，将case_name修改成用例名称，如：test_unary_pointwise_ops.py::test_accuracy_isnan[dtype2-shape4]
        # pytest test_binary_pointwise_ops.py::test_accuracy_pow[dtype0-shape4] --ref cpu -sv
        # pytest -sv

        # 检查上一命令（pytest）执行是否成功
        if [ $? -ne 0 ]; then
            echo "accuracy exec fail, op: $op_name"
        else
            echo "accuracy exec succ, op: $op_name"
        fi

        unset TRITON_ALL_BLOCKS_PARALLEL
        unset ENABLE_UNPUBLISHED_FEATURE

        # 修改日志文件名称（由于每次执行会被覆盖，修改一下名称保留日志）
        if [ -f "$LOG_NAME" ]; then
            mv "$LOG_NAME" "result_${op_name}.json" && echo "rename file succ: $LOG_NAME -> result_${op_name}.json"
        else
            echo "file not exist: $LOG_NAME"
            exit 1
        fi
    done
    echo "all accuracy test exec done"

elif [ "$param" == "benchmark" ]; then
    # 进入目标目录
    cd "$DIR_BENCHMARK" || { echo "cannot enter $DIR_BENCHMARK"; exit 1; }

    # 循环执行Python脚本，每次替换一个参数
    for op_name in "${OPS[@]}"; do

        # 对特定OP进行处理
        case $op_name in
        "scaled_dot_product_attention")
            op_name="attention"
            ;;
        "mse_loss")
            op_name="MSELoss"
            ;;
        "skip_layer_norm")
            op_name="skip_layernorm"
            ;;
        "repeat_interleave")
            op_name="repeat_interleave_tensor"
            ;;
        "apply_rotary_pos_emb" | "linspace" | "rms_norm")
            continue
            ;;
        esac

        if [[ "$GRID_LIMITED_OPS" =~ "$op_name" ]]; then
            # 开启环境变量处理grid问题
            export TRITON_ALL_BLOCKS_PARALLEL=1
            export ENABLE_UNPUBLISHED_FEATURE=1
        fi
        echo "running op test: pytest -m $op_name --level core --record log"
        pytest -m $op_name --level core --record log
        # 检查上一命令（pytest）执行是否成功
        if [ $? -ne 0 ]; then
            echo "perf exec fail, op: $op_name"
        else
            echo "perf exec succ, op: $op_name"
        fi

        unset TRITON_ALL_BLOCKS_PARALLEL
        unset ENABLE_UNPUBLISHED_FEATURE
    done
    echo "all perf test exec done"
else
    echo "wrong parameter!!!"
    exit 1
fi
