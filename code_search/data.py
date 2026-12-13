"""Read CSN-Python query–code pairs and candidate pools."""

from common.data import binary_label, jsonl


def legacy_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            label, url, _, query, code = line.rstrip("\r\n").split("<CODESPLIT>", 4)
            yield {
                "label": label, "id": url,
                "query": query, "code": code,
            }


def read_records(path, *, pool_size=None, positive_at=None):
    rows = jsonl(path) if path.suffix == ".jsonl" else legacy_rows(path)
    records = []
    for offset, row in enumerate(rows):
        query = row["query"] if "query" in row else row["nl"]
        code = row["code"]
        if pool_size is None:
            query_id = row.get("query_id", query)
            label = binary_label(row["label"])
        else:
            pool_index, position = divmod(offset, pool_size)
            query_id = pool_index
            if positive_at == "first":
                label = int(position == 0)
            elif positive_at == "diagonal":
                label = int(position == pool_index)
            else:
                label = binary_label(row["label"])
        records.append({
            "id": str(row.get("id", offset)), "query_id": str(query_id),
            "query": query.replace("<s>", "").replace("</s>", ""),
            "code": code.replace("<s>", "").replace("</s>", ""),
            "label": label,
        })
    if pool_size and len(records) % pool_size:
        raise ValueError(f"{path} must contain complete pools of {pool_size} pairs.")
    if positive_at == "diagonal" and len(records) > pool_size ** 2:
        raise ValueError("The file has more diagonal pools than candidate positions.")
    return records
