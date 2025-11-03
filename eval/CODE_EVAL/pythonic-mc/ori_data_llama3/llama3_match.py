import json
import re

def extract_answers_from_json(answers_file_path):
    # 读取答案 JSON 文件
    with open(answers_file_path, 'r') as file:
        data = json.load(file)

    # 定义正则表达式，匹配左括号、左方括号或左花括号后跟字母 A 到 Z（不区分大小写）
    pattern = re.compile(r'[\(\[\{]\s*(\d{1,2}|[A-Z])', re.IGNORECASE)

    extracted_answers = []
    none_count = 0  # 计数 None 的数量

    for entry in data:
        answer = entry.get('answer', '')  # 获取 answer 字段
        answer_stripped = answer.lstrip()  # 去除前导空格

        # 检查答案是否以大写字母 A-D 开头
        if re.match(r'^[A-D]', answer_stripped):
            extracted_answers.append(answer_stripped[0])
            continue

        # 查找所有匹配的字符串
        matches = pattern.findall(answer)

        if matches:
            # 如果找到了匹配项，取最后一个匹配项并转换为大写
            last_match = matches[-1].strip()
            if last_match.isdigit():
                num = int(last_match)
                if 1 <= num <= 26:
                    # 将数字转换为对应的大写字母
                    extracted_answers.append(chr(num + 64))
                else:
                    extracted_answers.append(None)
                    none_count += 1
            else:
                extracted_answers.append(last_match.upper())
        else:
            extracted_answers.append(None)  # 没有匹配到时返回 None
            none_count += 1  # 增加 None 计数

    return extracted_answers, none_count


def get_correct_answers(correct_file_path):
    """
    读取JSONL格式的正确答案文件，提取每行的Answer字段并转换为大写
    
    参数:
        correct_file_path: JSONL文件路径，每行格式为{"A":"...", "B":"...", "Answer":"..."}
    
    返回:
        List[str]: 包含所有Answer字段值（大写）的列表
    """
    correct_answers = []
    
    with open(correct_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                entry = json.loads(line.strip())  # 解析单行JSON[3,5](@ref)
                answer = entry.get('Answer', '')  # 获取Answer字段[1,4](@ref)
                correct_answers.append(answer.upper())  # 转换为大写[6](@ref)
            except json.JSONDecodeError:
                continue  # 跳过无效行[2](@ref)
    
    return correct_answers

def calculate_accuracy(extracted_answers, correct_answers):
    # 计算准确率
    total = len(extracted_answers)
    correct_count = 0
    
    for extracted, correct in zip(extracted_answers, correct_answers):
        if extracted and extracted == correct[-1].upper():  # 统一转换为大写进行比较
            correct_count += 1
    
    accuracy = correct_count / total if total > 0 else 0
    return accuracy


# 调用函数并打印提取的结果、准确率和 None 的数量
answers_file_path = "LLAMA3_MATHQA_EVAL.json"  # 替换为你的答案 JSON 文件路径
correct_file_path = "AI_School_main_vllm/src/data/eval_datasets/pythonio-mc/test.jsonl"  # 替换为你的正确答案 JSON 文件路径

# 提取答案和正确答案
extracted_answers, none_count = extract_answers_from_json(answers_file_path)
correct_answers = get_correct_answers(correct_file_path)

# 计算准确率
accuracy = calculate_accuracy(extracted_answers, correct_answers)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Number of None entries: {none_count}")

