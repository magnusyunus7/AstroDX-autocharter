"""python tools/adx_check.py FILE.adx   opens the finished .adx the way the game would: files, header, strict parse, song length, every note inside the song"""
import zipfile,sys,os,re; sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from autochart import simai
z=zipfile.ZipFile(sys.argv[1]); print(z.testzip(),[(i.filename,i.file_size) for i in z.infolist()])
m=z.read(next(n for n in z.namelist() if n.endswith('maidata.txt'))).decode('utf-8'); h,b=m.split('&inote_5='); print(h); n,i=simai.parse_chart(b,strict=True); print(len(n),i['errors'],'first %.3f last %.3f'%tuple(float(re.search('&first=(.*)',h)[1])+x['sec'] for x in(n[0],n[-1]))); print('dummy text left' if 'dummy' in m else 'no dummy text')
