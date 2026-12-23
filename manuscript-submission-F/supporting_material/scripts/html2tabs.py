import json,sys,re
from pathlib import Path
h=Path(sys.argv[1]).read_text(encoding='utf-8')
t=h[h.index('const TABS = ')+13:h.index(';\nconst META')]
m=h[h.index('const META = ')+13:]; m=m[:m.index(';\n')]
Path(sys.argv[2]).write_text(json.dumps({"tabs":json.loads(t),"meta":json.loads(m)}))
