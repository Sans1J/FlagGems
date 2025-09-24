import pandas as pd
import csv
import json
import os

def get_files_with_extension(directory, extension):
    file_list = []
    for filename in os.listdir(directory):
        if filename.endswith(extension):
            file_list.append(filename)
    return file_list

def flatten_json(nested_json, prefix=''):
    items = []
    for k, v in nested_json.items():
        new_key = prefix + k
        if isinstance(v, dict):
            items.extend(flatten_json(v, new_key + '_').items())
        elif isinstance(v, list):
            if k == "shape_detail":
                items.append((new_key, v))
                continue
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    items.extend(flatten_json(item, new_key + f'_{i}_').items())
                else:
                    items.append((new_key + f'_{i}', item))
        else:
            items.append((new_key, v))
    return dict(items)


def json_log_to_csv(file_name, global_df=None):
    print("==================== now: ", file_name)
    dump_flag = False if global_df is not None else True
    df = None
    with open(file_name) as f:
        for line in f.readlines():
            line = line.replace("[INFO] ", "")

            data = json.loads(line)
            j = pd.DataFrame([flatten_json(data)])
            if df is None:
                df = j
            else:
                df = pd.concat([df, j])

    # if df is not None:
    #     df.to_csv(file_name + ".csv", encoding='utf-8')

    preserved_cols = ['op_name',
                                'dtype',
                                ]
    for i in range(5):
        preserved_cols.append(f'result_{i}_shape_detail')
        preserved_cols.append(f'result_{i}_latency_base')
        preserved_cols.append(f'result_{i}_latency')
        preserved_cols.append(f'result_{i}_speedup')
        preserved_cols.append(f'result_{i}_tflops')

    try:
        pruned_df = df[preserved_cols]
    except:
        print("There is something wrong in ", file_name)
        return global_df

    if dump_flag:
        op_name = df.iloc[0]['op_name']
        pruned_df.to_csv(op_name + ".csv", encoding='utf-8')
    else:
        if global_df.empty:
            return pruned_df
        else:
            return pd.concat([global_df, pruned_df])

    return None

directory_path = "./"
file_extension = ".log"
files = get_files_with_extension(directory_path, file_extension)

### choose one!
# global_df = None
global_df = pd.DataFrame()

for file in files:
    global_df = json_log_to_csv(file, global_df)

if global_df is not None:
    global_df.to_csv("all_in_one.csv", encoding='utf-8', index=False)
    global_df.to_excel("all_in_one.xlsx", index=False)

############################## Backup
# latency_base = 0
# latency = 0
# speedup = 0
# tflops = 0
# for i in range(5):
#     latency_base += df[f'result_{i}_latency_base']
#     latency += df[f'result_{i}_latency']
#     speedup += df[f'result_{i}_speedup']
#     tflops += df[f'result_{i}_tflops']

# pruned_df['result_0_latency_base'] = latency_base / 5.0
# pruned_df['result_0_latency'] = latency / 5.0
# pruned_df['result_0_speedup'] = speedup / 5.0
# pruned_df['result_0_tflops'] = tflops / 5.0

# with open("result-m_abs--level_core--record_log.log") as f:
#     for line in f.readlines():
#         line = line.replace("[INFO] ", "")
#         j = json.loads(line)
#         print("======")
#         print(j)
#         print("======")

# j.to_csv("result-m_abs--level_core--record_log.csv", encoding='utf-8')

# df.to_csv("result-m_abs--level_core--record_log.csv", encoding='utf-8')