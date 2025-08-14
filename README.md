复现方式:
由于上传文件大小限制,原数据与预处理数据未上传,需要烦请测试人员下载:

原数据链接:`https://figshare.com/articles/software/shu_dataset/19228725/1`

将
`finetune_evaluator`,`finetune_main`,`finetune_trainer`三个文件换为`.py`文件
`models/cbramod`,`models/criss_cross_transformer`,`model_for_shu`三个文件夹换为`.py`文件夹
`datasets/pretraining_dataset`,`shu_dataset`两个文件夹换为`.py`文件夹
`ultils`文件夹下所有文件换为`.py`文件

```py
pip install -r requirements.txt # 安装依赖
python finetune_main.py
```

基本信息:
`CBramod/data/datasets/BigDownstream/MODMA/files`为原数据,因上传文件大小限制,未上传,将下载后的数据存于该文件夹下即可

`CBramod/preprocessing/preprocessing_shu.py`为预处理脚本,`python preprocessing_shu.py`运行后会将原数据预处理为模型可用的格式

预处理后数据存于`CBramod/data/datasets/shu_datasets/processed`


