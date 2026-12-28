import sys
from pathlib import Path
from skimage.metrics import mean_squared_error
import numpy as np
import cv2

dataset = sys.argv[1]
src_name = sys.argv[2]

current_dir = Path(__file__).resolve().parent
src_im_dir = (current_dir / '..' / 'data' / dataset / src_name).resolve()

src_im_lst = sorted(src_im_dir.glob('*.png'))

tot = len(src_im_lst)
count = 0
dict = {}
QF_LST = [i for i in range(10,90)]

print(tot)

for quality in QF_LST:
    ans = []
    for src_im_path in src_im_lst:
        src_im = cv2.imread(str(src_im_path))
        src_im_name = src_im_path.name

        count += 1

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        encimg = cv2.imencode('.jpg', src_im, encode_param)[1].tobytes()
        nparr = np.frombuffer(encimg, np.byte)
        img2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        ans.append(mean_squared_error(src_im,img2))
    dict[quality] = np.average(ans)
print(dict)
