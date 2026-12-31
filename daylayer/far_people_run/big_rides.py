"""One detector looks at the 8 night rides with the larger input (1,280 points). usage: python big_rides.py <name>. Rules: RULES_BIG_INPUT.md"""
import os,sys; RES=os.environ['RES']; f=f'{RES}/rides/look_{sys.argv[1]}.jsonl'
if os.path.exists(f):                                    # a half written last line would spoil the next one
    b=open(f,'rb').read(); k=b.rfind(b'\n')+1
    if k<len(b): open(f,'wb').write(b[:k])
import teach_far as T
T.SIZE=1280; T.rides(sys.argv[1])
