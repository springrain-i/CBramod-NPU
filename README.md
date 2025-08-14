# 复现流程:

## 安装依赖

`pip install -r requirements.txt`

## 创建文件夹
创建文件夹`CBramod/data/datasets/BigDownstream/MODMA/files`,`CBramod/data/datasets/shu_datasets/processed`
- `CBramod/data/datasets/BigDownstream/MODMA/files`存储原数据,因上传文件大小限制,未上传,将下载后的数据存于该文件夹下即可
- 预处理后数据会存于`CBramod/data/datasets/shu_datasets/processed`


## 数据下载
原数据链接:`https://figshare.com/articles/software/shu_dataset/19228725/1`

点击下载后(约4.22GB),将其中的`mat.zip`文件夹内容解压至`CBramod/data/datasets/BigDownstream/MODMA/files`
完成后`CBramod/data/datasets/MODMA/files/`下会有类似于`sub-001_set-01_task****.mat`的文件

## 数据预处理
`CBramod/preprocessing/preprocessing_shu.py`为预处理脚本

`python preprocessing_shu.py`运行后会将原数据预处理为模型可用的格式,完成后`CBramod/data/datasets/shu_datasets/processed`下会有`data.mdb`,`lock.mdb`两个文件

## 运行模型

```py
python finetune_main.py
```




