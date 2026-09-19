
# Configuration added for the code distribution.
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]

import pandas as pd
import random
import string
import os
import logging
import re
import unicodedata

# 设置日志记录，输出到文件和控制台，便于调试
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('masker_debug.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# 定义标点符号集合（包含英文标点）
punctuation = set(string.punctuation)

def is_chinese_char(char):
    """检查字符是否为中文字符，包含 CJK 统一汉字和扩展字符"""
    return ('\u4e00' <= char <= '\u9fff' or 
            '\u3400' <= char <= '\u4dbf' or 
            '\u20000' <= char <= '\u2a6df')

def is_punctuation(char):
    """检查字符是否为标点符号（仅限ASCII和CJK标点，不包括全角字母）"""
    return char in punctuation or re.match(r'[\u3000-\u303f]', char) is not None

def fullwidth_to_halfwidth(text):
    """将全角字符转换为半角字符"""
    return unicodedata.normalize('NFKC', text)

def clean_illegal_chars(text):
    """移除 Excel 中不支持的非法控制字符，并将全角字符转换为半角"""
    if not isinstance(text, str):
        text = str(text)
    text = fullwidth_to_halfwidth(text)
    cleaned = re.sub(r'[\x00-\x1F\x7F]', '', text)
    logging.debug(f'清理非法字符: 输入={text[:100]}..., 输出={cleaned[:100]}..., 长度={len(cleaned)}')
    return cleaned

def tokenize_mixed_text(text):
    """
    分词中英混合文本。
    - 中文字符按单个字符分割，标记为 'word'。
    - 英文单词按 ASCII 字母、数字或下划线分组，标记为 'word'。
    - 支持占位符 '____' 或 '_____'，标记为 'blank'。
    - 标点、空格和其他字符按原逻辑处理。
    """
    tokens = []
    i = 0
    while i < len(text):
        char = text[i]
        if text[i:i+5] == '_____':
            tokens.append(('blank', '_____'))
            i += 5
            logging.debug(f'Found blank: _____ at position {i-5}')
        elif text[i:i+4] == '____':
            tokens.append(('blank', '____'))
            i += 4
            logging.debug(f'Found blank: ____ at position {i-4}')
        elif is_chinese_char(char):
            tokens.append(('word', char))
            i += 1
            logging.debug(f'Found Chinese character: {char} at position {i-1}')
        elif char.isascii() and (char.isalnum() or char == '_'):
            j = i
            while j < len(text) and text[j].isascii() and (text[j].isalnum() or text[j] == '_'):
                j += 1
            word = text[i:j]
            tokens.append(('word', word))
            i = j
            logging.debug(f'Found English word: {word} from position {i} to {j}')
        elif char.isspace():
            j = i
            while j < len(text) and text[j].isspace():
                j += 1
            space = text[i:j]
            tokens.append(('space', space))
            i = j
            logging.debug(f'Found space: {space} from position {i} to {j}')
        elif is_punctuation(char):
            tokens.append(('punct', char))
            i += 1
            logging.debug(f'Found punctuation: {char} at position {i-1}')
        else:
            tokens.append(('other', char))
            i += 1
            logging.debug(f'Found other character: {char} at position {i-1}')
    logging.debug(f'分词结果: 文本={text[:100]}..., tokens={tokens}, token_count={len(tokens)}')
    return tokens

def mask_chinese_words(text, mask_prob=0.2):
    """将中英文混合文本的单词以 '[mask]' 进行掩码，掩码所有单词，跳过标点和占位符，并记录掩码位置"""
    if not isinstance(text, str) or not text.strip():
        logging.warning(f'无效输入: 文本={text}')
        return text, "无单词可掩码"

    # 清理输入文本
    cleaned_text = clean_illegal_chars(text)
    logging.debug(f'清理后的输入: {cleaned_text}')

    # 分割提示和代码（假设格式为"提示_____。代码"或"提示____。代码"）
    parts = cleaned_text.split('_____。', 1)
    if len(parts) == 2 and parts[1].strip():
        prompt = parts[0] + '_____。'
        code = parts[1]
        logging.debug(f'分割结果: 提示={prompt}, 代码={code[:100]}...')
        # 只对代码部分进行掩码
        masked_code, details = mask_code(code, mask_prob)
        result_text = prompt + masked_code
        return result_text, details
    parts = cleaned_text.split('____。', 1)
    if len(parts) == 2 and parts[1].strip():
        prompt = parts[0] + '____。'
        code = parts[1]
        logging.debug(f'分割结果: 提示={prompt}, 代码={code[:100]}...')
        # 只对代码部分进行掩码
        masked_code, details = mask_code(code, mask_prob)
        result_text = prompt + masked_code
        return result_text, details
    else:
        # 对于无代码的题目，掩码所有单词
        logging.debug('未找到提示和代码分隔符，尝试掩码所有单词')
        return mask_prompt(cleaned_text, mask_prob)

def mask_code(code, mask_prob):
    """对代码部分进行单词掩码，返回掩码后的文本和详情"""
    tokens = tokenize_mixed_text(code)
    logging.debug(f'代码分词: {tokens}')

    # 查找可掩码的单词（排除 '[mask]' 和占位符）
    eligible_words = []
    word_number = 1
    
    for idx, (token_type, token_value) in enumerate(tokens):
        if token_type == 'word' and token_value not in ['____', '_____', '[mask]']:
            eligible_words.append((word_number, idx, token_type, token_value))
            word_number += 1
    
    num_eligible = len(eligible_words)
    logging.debug(f'可掩码单词: 数量={num_eligible}, 单词={[(num, word) for num, idx, typ, word in eligible_words]}')
    
    if num_eligible == 0:
        logging.warning(f'无单词可掩码: 代码={code[:100]}...')
        return code, "无单词可掩码"
    
    # 修改点：确保至少掩码一个单词（如果有可掩码单词）
    num_to_mask = max(1, round(mask_prob * num_eligible)) if num_eligible > 0 else 0
    if num_to_mask > num_eligible:
        num_to_mask = num_eligible
    
    logging.debug(f'计算掩码数量: num_eligible={num_eligible}, mask_prob={mask_prob}, num_to_mask={num_to_mask}')
    
    if num_to_mask == 0:
        logging.info(f'未应用掩码: 由于概率计算，num_to_mask=0')
        return code, "未应用掩码"
    
    to_mask = random.sample(eligible_words, num_to_mask)
    to_mask_indices = sorted([item[1] for item in to_mask])
    masked_word_info = [(item[0], item[3]) for item in to_mask]
    logging.debug(f'选中掩码: to_mask={[(num, word) for num, idx, typ, word in to_mask]}, indices={to_mask_indices}')
    
    # 构建掩码后的文本
    result_parts = []
    for idx, (token_type, token_value) in enumerate(tokens):
        if idx in to_mask_indices:
            result_parts.append('[mask]')
        else:
            result_parts.append(token_value)
    logging.debug(f'结果部分: {result_parts}')
    
    result_text = ''.join(result_parts)
    result_text = clean_illegal_chars(result_text)
    logging.debug(f'最终输出文本: {result_text}')
    
    if masked_word_info:
        details_str = f"掩码单词: {', '.join([f'{num}(\'{word}\')' for num, word in masked_word_info])}"
    else:
        details_str = "未应用掩码"
    
    logging.info(f'掩码结果: 输入={code[:100]}..., 输出={result_text[:100]}..., 详情={details_str}, 掩码数量={num_to_mask}')
    return result_text, details_str

def mask_prompt(text, mask_prob):
    """对无代码的提示部分进行单词掩码，掩码所有单词"""
    tokens = tokenize_mixed_text(text)
    logging.debug(f'提示分词: {tokens}')

    # 选择所有单词（包括英文和中文字符）
    eligible_words = []
    word_number = 1
    
    for idx, (token_type, token_value) in enumerate(tokens):
        if token_type == 'word' and token_value not in ['____', '_____', '[mask]']:
            eligible_words.append((word_number, idx, token_type, token_value))
            word_number += 1
    
    num_eligible = len(eligible_words)
    logging.debug(f'可掩码单词: 数量={num_eligible}, 单词={[(num, word) for num, idx, typ, word in eligible_words]}')
    
    if num_eligible == 0:
        logging.warning(f'无单词可掩码: 文本={text[:100]}...')
        return text, "无单词可掩码"
    
    # 修改点：确保至少掩码一个单词（如果有可掩码单词）
    num_to_mask = max(1, round(mask_prob * num_eligible)) if num_eligible > 0 else 0
    if num_to_mask > num_eligible:
        num_to_mask = num_eligible
    
    logging.debug(f'计算掩码数量: num_eligible={num_eligible}, mask_prob={mask_prob}, num_to_mask={num_to_mask}')
    
    if num_to_mask == 0:
        logging.info(f'未应用掩码: 由于概率计算，num_to_mask=0')
        return text, "未应用掩码"
    
    to_mask = random.sample(eligible_words, num_to_mask)
    to_mask_indices = sorted([item[1] for item in to_mask])
    masked_word_info = [(item[0], item[3]) for item in to_mask]
    logging.debug(f'选中掩码: to_mask={[(num, word) for num, idx, typ, word in to_mask]}, indices={to_mask_indices}')
    
    # 构建掩码后的文本
    result_parts = []
    for idx, (token_type, token_value) in enumerate(tokens):
        if idx in to_mask_indices:
            result_parts.append('[mask]')
        else:
            result_parts.append(token_value)
    logging.debug(f'结果部分: {result_parts}')
    
    result_text = ''.join(result_parts)
    result_text = clean_illegal_chars(result_text)
    logging.debug(f'最终输出文本: {result_text}')
    
    if masked_word_info:
        details_str = f"掩码单词: {', '.join([f'{num}(\'{word}\')' for num, word in masked_word_info])}"
    else:
        details_str = "未应用掩码"
    
    logging.info(f'掩码结果: 输入={text[:100]}..., 输出={result_text[:100]}..., 详情={details_str}, 掩码数量={num_to_mask}')
    return result_text, details_str

class ChineseExcelMasker:
    def __init__(self, input_path, question_column="Question", seed=24):
        """初始化 ChineseExcelMasker 类，加载 Excel 文件并清理数据"""
        self.input_path = input_path
        self.question_column = question_column
        self.seed = seed
        random.seed(seed)
        if not os.path.exists(input_path):
            logging.error(f'输入文件不存在: {input_path}')
            raise FileNotFoundError(f'输入文件不存在: {input_path}')
        try:
            self.df = pd.read_excel(input_path, engine='openpyxl')
            if self.question_column not in self.df.columns:
                logging.error(f'未找到列 \'{self.question_column}\' 在 {input_path}')
                raise ValueError(f'未找到列 \'{self.question_column}\' 在 {input_path}')
            self.df[self.question_column] = self.df[self.question_column].apply(clean_illegal_chars)
            self.df = self.df[self.df[self.question_column].notnull() & (self.df[self.question_column] != '')]
            logging.info(f'成功加载 Excel 文件: {input_path}, 有效行数={len(self.df)}')
        except Exception as e:
            logging.error(f'无法读取 Excel 文件: {str(e)}')
            raise ValueError(f'无法读取 Excel 文件: {str(e)}')

    def apply_masking(self, text, mask_prob):
        """对中英文混合文本应用单词掩码（'[mask]'），返回处理后的文本和详情"""
        logging.info(f'处理文本: {text[:100]}...')
        if not text or not isinstance(text, str):
            logging.warning(f'无效文本: {text}')
            return text, "空文本或无效文本"
        smeared_text, details = mask_chinese_words(text, mask_prob=mask_prob)
        smeared_text = clean_illegal_chars(smeared_text)
        logging.debug(f'应用掩码: 输入={text[:100]}..., 输出={smeared_text[:100]}..., 详情={details}')
        return smeared_text, details

    def generate_masked_file(self, output_path, mask_prob=0.2):
        """为中英文混合文本生成掩码文件"""
        output_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_dir, exist_ok=True)
        
        if self.df.empty:
            logging.warning("无有效数据生成数据集")
            print("无有效数据生成数据集")
            return

        try:
            # 生成掩码文件
            df_masked = self.df.copy()
            df_masked['Smeared_Questions'], df_masked['Smearing_Details'] = zip(
                *df_masked[self.question_column].apply(
                    lambda x: self.apply_masking(x, mask_prob)
                )
            )
            df_masked['Smeared_Questions'] = df_masked['Smeared_Questions'].apply(clean_illegal_chars)
            df_masked.to_excel(output_path, index=False, engine='openpyxl')
            mask_count = df_masked['Smearing_Details'].str.contains("掩码单词").sum()
            print(f"生成掩码数据集: {output_path} (对 {mask_count} 行应用了掩码)")
            logging.info(f'生成掩码数据集: {output_path}, 掩码行数={mask_count}')
        except Exception as e:
            logging.error(f'生成数据集时出错: {str(e)}')
            print(f'生成数据集时出错: {str(e)}')

if __name__ == "__main__":
    input_file = str(_RELEASE_ROOT / 'data/multiple_ccna_english.xlsx')
    output_file_path = str(_RELEASE_ROOT / 'data/ccna_multiple_mask0.6.xlsx')
    mask_prob = 0.6
    
    try:
        masker = ChineseExcelMasker(input_file)
        masker.generate_masked_file(output_file_path, mask_prob)
    except Exception as e:
        logging.error(f'程序运行出错: {str(e)}')
        print(f'错误: {str(e)}')