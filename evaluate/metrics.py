import re


def is_valid_qijue(poem):
    """
    判断是否为七言绝句格式：
    4句，每句7字
    """

    parts = re.split("[，。]", poem)

    parts = [p for p in parts if p]

    if len(parts) != 4:
        return False

    for line in parts:
        if len(line) != 7:
            return False

    return True


def format_accuracy(poems):
    """
    格式合规率
    """

    if len(poems) == 0:
        return 0

    valid_count = 0

    for poem in poems:
        if is_valid_qijue(poem):
            valid_count += 1

    return valid_count / len(poems)


def repetition_rate(poem):
    """
    简单重复率：
    重复字数 / 总字数
    """

    text = poem.replace("，", "").replace("。", "")

    if len(text) == 0:
        return 0

    total = len(text)
    unique = len(set(text))

    return (total - unique) / total


if __name__ == "__main__":

    poems = [
        "春风又绿江南岸，落日还惊北陌尘。莫遣西园春意好，杏花零落小园春。",
        "春无复雨连朝风，夏阴云翳昼红雨。秋雨脚半欹苔春，冬有意莺无嗔云。"
    ]

    print("格式合规率：", format_accuracy(poems))

    for poem in poems:
        print(poem)
        print("是否合规：", is_valid_qijue(poem))
        print("重复率：", repetition_rate(poem))