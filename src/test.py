
def func1():
    import matplotlib.pyplot as plt
    import numpy as np

    # 创建示例数据
    data = [np.random.normal(0, std, 100) for std in range(1, 4)]

    print(data[0].shape)

    # 绘制箱线图
    plt.figure(figsize=(8, 6))
    plt.boxplot(data)
    plt.title('基本箱线图')
    plt.ylabel('数值')
    plt.show()

####################

def func2():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # 创建数据
    np.random.seed(42)
    data_dict = {
        'A': np.random.normal(100, 15, 200),
        'B': np.random.normal(90, 20, 200),
        'C': np.random.normal(110, 10, 200),
        'D': np.random.normal(95, 25, 200)
    }

    # 转换为列表形式
    data = list(data_dict.values())
    labels = list(data_dict.keys())

    # 绘制箱线图
    plt.figure(figsize=(10, 8))

    # 创建箱线图
    bp = plt.boxplot(data,
                    labels=labels,
                    patch_artist=True,  # 填充颜色
                    showmeans=True,     # 显示均值
                    meanline=True,      # 均值线
                    showfliers=True,    # 显示异常值
                    medianprops={'color': 'red', 'linewidth': 2},      # 中位数线属性
                    meanprops={'color': 'green', 'linewidth': 2},      # 均值线属性
                    boxprops={'color': 'black', 'facecolor': 'lightblue'},  # 箱体属性
                    whiskerprops={'color': 'black'},     # 须线属性
                    capprops={'color': 'black'})         # 上下边缘线属性

    # 为不同的箱体设置不同颜色
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    # 设置图表标题和标签
    plt.title('多组数据箱线图', fontsize=14, fontweight='bold')
    plt.xlabel('数据组', fontsize=12)
    plt.ylabel('数值', fontsize=12)
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.show()

####################
def func3():
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    # 创建DataFrame
    np.random.seed(123)
    df = pd.DataFrame({
        'Group1': np.random.normal(100, 10, 100),
        'Group2': np.random.normal(90, 15, 100),
        'Group3': np.random.normal(110, 8, 100),
        'Group4': np.random.normal(95, 12, 100)
    })

    # 方法1：直接使用DataFrame
    plt.figure(figsize=(10, 6))
    df.boxplot(grid=True)
    plt.title('Pandas DataFrame箱线图')
    plt.ylabel('数值')
    plt.show()

    # 方法2：添加更多自定义
    fig, ax = plt.subplots(figsize=(10, 6))
    df.boxplot(ax=ax,
            patch_artist=True,
            showmeans=True,
            boxprops=dict(facecolor='lightblue', color='blue'),
            medianprops=dict(color='red'),
            whiskerprops=dict(color='blue'),
            capprops=dict(color='blue'))

    ax.set_title('自定义箱线图', fontsize=14)
    ax.set_ylabel('测量值')
    ax.grid(True, alpha=0.3)
    plt.show()

def func4():
    import numpy as np
    import matplotlib.pyplot as plt

    # 创建分组数据
    np.random.seed(42)
    categories = ['Category1', 'Category2', 'Category3']
    sub_categories = ['A', 'B']

    data = []
    positions = []
    group_labels = []

    pos = 1
    for i, cat in enumerate(categories):
        for j, sub_cat in enumerate(sub_categories):
            # 为每个组创建一些数据
            data.append(np.random.normal(100 + pos*10, 10 + j*5, 100))
            positions.append(pos)
            group_labels.append(f'{cat}\n{sub_cat}')
            pos += 1
        pos += 1  # 组间间隔

    # 绘制分组箱线图
    plt.figure(figsize=(12, 8))
    bp = plt.boxplot(data, positions=positions,
                    patch_artist=True,
                    widths=0.6)

    # 设置颜色
    colors = ['lightblue', 'lightgreen'] * len(categories)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    # 设置x轴标签
    plt.xticks([1.5, 4.5, 7.5], categories)
    plt.title('分组箱线图示例', fontsize=14)
    plt.ylabel('数值')
    plt.xlabel('类别')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='lightblue', label='子类A'),
                    Patch(facecolor='lightgreen', label='子类B')]
    plt.legend(handles=legend_elements, loc='upper right')

    plt.grid(True, alpha=0.3)
    plt.show()

def func5():
    import matplotlib.pyplot as plt
    
    plt.figure()
    test = [[0.1, 0.2, 0.3],[0.1, 0.2, 0.3]]
    plt.boxplot(test)
    plt.show()
    
if __name__ == "__main__":
    # func2()
    func4()
    # func5()