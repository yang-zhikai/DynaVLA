import base64
from PIL import Image
import torch
import json
import io
from tqdm import tqdm
from torch.utils.data import Dataset
from typing import Any


class TrainingDataset(Dataset):
    """pytorch 训练的训练数据需要以 Dataset 类的方式存储"""
    def __init__(self, features):
        """初始化 Dataset 类

        Args：
            data_dir: 数据保存路径。
        """
        self.features = features
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, index):
        return self.features[index]


class Feature:
    def __init__(
            self,
            messages: list[dict[str, str]],
            action_chunk: list[float],
            num_images: int,
            current_state: list[float]
    ):
        """
        Args:
            messages (List[Dict]): 消息列表，每个消息是一个字典，包含 'role' 和 'content' 键
            action_chunk (List[Dict]): N-DoF 的机器人动作列表。
        """
        self.messages = messages
        self.action_chunk = action_chunk
        self.num_images = num_images
        self.current_state = current_state



def find_assistant_content_sublist_indexes(l):
    '''
    A message from train_data/data.json may look like below:
        {
            "messages": [
                {'role': 'user', 'content': [{'type': 'image', 'image': 'train_data/1.jpeg'}, {'type': 'text', 'text': '描述一下这个图片'}]}, 
                {'role': 'assistant', 'content': [{'type': 'text', 'text': '这张图片展示了一位年轻女子和她的狗在海滩上玩耍的场景。女子穿着格子衬衫和黑色裤子，坐在沙滩上，与她的金毛犬互动。她们的手臂伸展着，似乎在进行某种游戏或训练。背景是广阔的海洋和晴朗的天空，阳光洒在沙滩上，营造出温暖而宁静的氛围。整体画面充满了快乐和放松的感觉。'}]}
            ]
        }
    After apply_chat_template, the text will look like below:
        ['<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>描述一下这个图片<|im_end|>\n<|im_start|>assistant\n这张图片展示了一位年轻女子和她的狗在海滩上玩耍的场景。女子穿着格子衬衫和黑色裤子，坐在沙滩上，与她的金毛犬互动。她们的手臂伸展着，似乎在进行某种游戏或训练。背景是广阔的海洋和晴朗的天空，阳光洒在沙滩上，营造出温暖而宁静的氛围。整体画面充满了快乐和放松的感觉。<|im_end|>\n']

    This function tries to find the indexes of the assistant content in the input_ids list to build labels.
    '''
    # (Pdb++) processor.tokenizer.encode("<|im_start|>assistant")
    # [151644, 77091]
    # (Pdb++) processor.tokenizer.encode("<|im_end|>")
    # [151645]

    start_indexes = []
    end_indexes = []

    # Iterate through the list to find starting points
    for i in range(len(l) - 1):
        # Check if the current and next element form the start sequence
        if l[i] == 151644 and l[i + 1] == 77091:
            start_indexes.append(i+3)
            # Now look for the first 151645 after the start
            for j in range(i + 2, len(l)):
                if l[j] == 151645:
                    end_indexes.append(j)
                    break  # Move to the next start after finding the end

    return list(zip(start_indexes, end_indexes))


def convert_data_to_features(args, instruction_data: dict[str, Any]):
    """处理数据, 数据中的 key 如下。
        Args:
            instruction_data (dict[str, Any]): 包含训练数据的字典，其中包含以下键：
                instruction: 指令。 
                text_response: 文本动作序列, 
                action_chunk: N-DoF 的机器人动作列表。
                history：动作序列历史。
                third_image：第三视角场景图片。
                wrist_image：手部视角图片。
    """
    features = []
    for line in tqdm(instruction_data):
        instruction = line["instruction"]
        action_chunk = line["action_chunk"]
        previous_actions = line["pre_actions"]
        
        image_bytes = base64.b64decode(line["image"].encode('utf-8'))
        # 2. 创建一个内存中的字节流缓冲区，并将解码后的二进制数据写入
        image_buffer = io.BytesIO(image_bytes)
        # 3. 使用 Pillow 从缓冲区中打开图像
        #    Pillow 会自动识别图像格式 (PNG, JPEG, etc.)
        image = Image.open(image_buffer)

        pre_image_bytes = base64.b64decode(line["pre_image"].encode('utf-8'))
        pre_image_buffer = io.BytesIO(pre_image_bytes)
#       --- 结束添加调试代码 --
        # 3. 使用 Pillow 从缓冲区中打开图像
        #    Pillow 会自动识别图像格式 (PNG, JPEG, etc.)
        pre_image = Image.open(pre_image_buffer)


        # 组合成模型能够识别的格式。注意，这里使用了processor.apply_chat_template方法，它将messages列表中的每个元素转换为一个字符串，并添加了适当的分隔符。

        action_tokens = "".join([f"<|action_step_{i+1}|>" for i in range(35)])
        

        assistant_message = "Action_chunk:\n" + action_tokens
        # if pre_image is None or history is None:
        # messages = [
        #     {
        #         "role": "user",
        #         "content":[
        #             {
        #                 "type": "text",
        #                 "text": "Current step View image:"
        #             },
        #             {
        #                 "type": "image",
        #                 "image": image,
        #                 "resized_height": 224,
        #                 "resized_width": 224,
        #             },

        #             {
        #                 "type": "text",
        #                 "text": f"What are the next actions to {instruction}?"
        #             }
        #         ]
        #     },
        #     {
        #         "role": "assistant",
        #         "content": [{"type": "text", "text": assistant_message}]
        #     }
        # ]
        
        # # else:
        messages = [
                {
                    "role": "user",
                    "content":[

                        {
                            "type": "text",
                            "text": "Previous view image:"
                        },
                        {
                            "type": "image",
                            "image": pre_image,
                            "resized_height": 224,
                            "resized_width": 224,
                        },
                        {
                            "type": "text",
                            "text": "Previous actions of robot are:"
                        },
                        {
                            "type": "state"
                        },
                        {
                            "type": "text",
                            "text": "Image change based on the actions:"
                        },
                        {
                            "type": "change"
                        },
                        {
                            "type": "text",
                            "text": "Current view image:"
                        },
                        {
                            "type": "image",
                            "image": image,
                            "resized_height": 224,
                            "resized_width": 224,
                        },
                        {
                            "type": "text",
                            "text": f"Based on above messages, what are the next actions to {instruction}?"
                        }
                    ]
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_message}]
                }
            ]
        num_images = 2
        features.append(Feature(
                messages=messages,
                num_images = num_images,
                current_state = previous_actions,
                action_chunk=action_chunk
            ))
    return features


def data_collator(features, processor):
    """将处理好的数据转为 Tensor 类型

    Args:
        features (Features): 转为 Features 类型的处理好的数据 .
        processor (AutoProcessor): 模型的数据处理类.
    """
    messages = [f.messages for f in features]
    current_states = [f.current_state for f in features]
    num_images = [f.num_images for f in features] 
    action_chunks = [f.action_chunk for f in features]

    # (Pdb++) processor.tokenizer.encode("<|im_start|>assistant")
    # [151644, 77091]
    # (Pdb++) processor.tokenizer.encode("<|im_end|>")
    # [151645]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        padding=True,
        return_tensors="pt"
    )
        
    input_ids_lists = inputs['input_ids'].tolist()

    assert len(messages) == len(input_ids_lists)

    # labels_list = []
    # for ids_list in input_ids_lists:
    #     label_ids = [-100] * len(ids_list)
    #     for begin_end_indexs in find_assistant_content_sublist_indexes(ids_list):
    #         label_ids[begin_end_indexs[0]:begin_end_indexs[1]+1] = ids_list[begin_end_indexs[0]:begin_end_indexs[1]+1]
    #     labels_list.append(label_ids)
    # labels_ids = torch.tensor(labels_list, dtype=torch.long)
    # inputs["labels"] = labels_ids
    inputs["num_images"] = torch.tensor(num_images, dtype=torch.long)
    inputs["current_state"] = torch.tensor(current_states, dtype=torch.bfloat16)
    inputs["action_chunk"] = torch.tensor(action_chunks)
    return inputs
