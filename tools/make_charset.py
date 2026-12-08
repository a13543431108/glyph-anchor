# -*- coding: utf-8 -*-
"""生成 custom_chars.txt（决定字库里有哪些字）。

用法：
    python make_charset.py ui         # 界面/办公常用 ~400 字（默认推荐给自训练场景）
    python make_charset.py gb1        # GB2312 一级汉字 3755（相当于只砍掉生僻二级字）
    python make_charset.py 我的词表.txt  # 用你自己的字表（每行随意，重复无所谓，非汉字字符忽略）

生成后重启 app 会自动按这个字集重建字库；把 custom_chars.txt 删掉就回到全字库。
"""
import os, sys
import string

NEW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(NEW, "custom_chars.txt")

PUNCT = ("（），。、：；！？《》〈〉“”‘’【】〖〗〔〕…—·～％＃＠＆＊＋－＝／＜＞［］｛｝｜"
         + string.punctuation)

UI_WORDS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞"
    "设置确认取消上传下载搜索登录退出文件文件夹保存删除编辑复制粘贴撤销重做新建打开关闭窗口菜单工具栏帮助关于版本更新安装卸载启动停止运行调试编译部署服务器数据库接口参数配置日志错误警告提示成功失败加载刷新缓存连接断开网络账户密码注册验证授权权限用户管理系统桌面设备驱动程序源码脚本终端命令行打印"
    "点击这里截图识别准确率很高了手写多字天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏"
    "价格含税元件个数第页共条项目名称备注说明地址电话邮箱日期时间分钟秒小时天周月份年"
)

def gb1():
    out = []
    for high in range(176, 215):
        for low in range(161, 255):
            try:
                c = bytes([high, low]).decode("gb2312")
                if c >= "\u4e00" and c <= "\u9fff":
                    out.append(c)
            except Exception:
                pass
        if high >= 215:
            break
    # 一级汉字止于 0xD7 行；0xD8+ 才是二级
    return "".join(c for c in out)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ui"
    if mode == "ui":
        chars = UI_WORDS
    elif mode == "gb1":
        chars = gb1()
    else:
        with open(mode, encoding="utf-8") as f:
            chars = f.read()
    # 去重 + 只留可见字符
    uniq = []
    seen = set()
    for c in chars:
        if c.isspace() or c in seen:
            continue
        seen.add(c)
        uniq.append(c)
    text = "".join(uniq)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    cjk = sum(1 for c in uniq if "\u4e00" <= c <= "\u9fff")
    print("写入 %s：%d 个字符（汉字 %d）" % (os.path.basename(OUT), len(uniq), cjk))
    print("重启 app 生效；删掉这个文件即恢复全字库。")

if __name__ == "__main__":
    main()
