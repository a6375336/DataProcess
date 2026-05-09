from bag2data import DataExtractor

# 画关节柔顺度图：直接用rosbag中的数据
def main():
    
    extractor = DataExtractor()
    
    extractor.plot_box_data()
    
    # extractor.plot_time_data()
    
def bagToTxt():
    from bag2txt import Bag2Txt
    
    b2t = Bag2Txt()
    b2t.process()

if __name__ == "__main__":
    # main()
    
    bagToTxt()