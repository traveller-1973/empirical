"""Read Devign JSONL splits."""

from common.data import binary_label, jsonl


def read_records(path, *, lex_c=False):
    if lex_c:
        from tree_sitter import Language, Parser
        import tree_sitter_c

        parser = Parser(Language(tree_sitter_c.language()))

    records = []
    for offset, row in enumerate(jsonl(path)):
        code = row["func"] if "func" in row else row["code"]
        if lex_c:
            source = code.encode("utf-8")
            root = parser.parse(source).root_node
            code = " ".join(c_tokens(root, source))
        else:
            code = " ".join(code.split())
        records.append({
            "id": str(row.get("idx", row.get("id", offset))),
            "code": code,
            "label": binary_label(row["target"] if "target" in row else row["label"]),
        })
    return records


def c_tokens(node, source):
    if node.type == "comment" or node.is_missing:
        return
    if not node.children:
        yield source[node.start_byte:node.end_byte].decode("utf-8")
        return
    for child in node.children:
        yield from c_tokens(child, source)
