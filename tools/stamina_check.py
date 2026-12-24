"""python tools/stamina_check.py CHART LEVEL : is this chart too tiring for its level and tempo?"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import feel, simai
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8").read()
t = t.split("&inote_5=")[1].split("\n&")[0] if "&inote_5=" in t else t
print(os.path.basename(sys.argv[1]), len(simai.parse_chart(t)[0]), "notes")
print(feel.report(simai.parse_chart(t)[0], float(sys.argv[2])))
