# Data_loading

## CAVEdata 读取

数据目录默认结构：

```
Dataset/CAVEdata/
  X/*.mat   -> HR HSI，键名 msi，形状 (512, 512, 31)
  Y/*.mat   -> RGB，键名 RGB，形状 (512, 512, 3)
  Z/*.mat   -> LR HSI，键名 Zmsi，形状 (16, 16, 31)
```

Python 端读取示例见 `demo_cave_loader.py`。

