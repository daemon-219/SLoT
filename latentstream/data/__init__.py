import re

STREAM_COLD_START_20K = {
    "annotation_path": "./datasets/streaming_qa_20k.jsonl",
    "data_path": "/path/to/data",
}

STREAM_COLD_START_50K = {
    "annotation_path": "./datasets/streaming_qa_50k.jsonl",
    "data_path": "/path/to/data",
}

STREAM_COLD_START_80K = {
    "annotation_path": "./datasets/streaming_qa_80k.jsonl",
    "data_path": "/path/to/data",
}

data_dict = {
    "stream_cold_start_20k": STREAM_COLD_START_20K,
    "stream_cold_start_50k": STREAM_COLD_START_50K,
    "stream_cold_start_80k": STREAM_COLD_START_80K,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list
