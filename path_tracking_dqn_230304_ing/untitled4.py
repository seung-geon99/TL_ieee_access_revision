import pandas as pd
from openpyxl import load_workbook, Workbook
import random
import os
import numpy as np

# 엑셀 파일 경로
file_path = 'D:/ysg/240930_DQN_Transfer_J_result/1.xlsx'

# 파일이 존재하는지 확인하고, 존재하지 않으면 새로 생성
if not os.path.exists(file_path):
    # 새 워크북 생성
    wb = Workbook()
    wb.save(file_path)

# 엑셀 파일 열기
workbook = load_workbook(file_path)

# 각 시트가 존재하는지 확인하고 없으면 생성
sheets = ['reward mean', 'distance mean', 'orientation error mean', 'avg velocity mean', 
          'total timestep', 'Max Distance', 'Max Orientaion', 'Lateral_Errors', 'x_coor_snap', 'y_coor_snap']

for sheet_name in sheets:
    if sheet_name not in workbook.sheetnames:
        workbook.create_sheet(title=sheet_name)

# 시트 선택
reward_sheet = workbook['reward mean']
distance_sheet = workbook['distance mean']
orientation_sheet = workbook['orientation error mean']
velocity_sheet = workbook['avg velocity mean']
timestep_sheet = workbook['total timestep']
max_distance_sheet = workbook['Max Distance']
max_orientation_sheet = workbook['Max Orientaion']
error_sheet = workbook['Lateral_Errors']
x_coor_sheet = workbook['x_coor_snap']
y_coor_sheet = workbook['y_coor_snap']

# 에피소드 데이터 저장하는 예시
num_episodes = 5  # 예시: 총 100 에피소드
i = 0  # 현재 열 인덱스

# 각 에피소드에 대한 데이터 저장
for episode in range(num_episodes):
    # 각 에피소드에 대한 데이터 계산 (여기서는 예시로 랜덤 값 사용)
    rlist_save = pd.Series([np.random.randint(1, 81)])  # 평균값을 저장할 데이터
    dList_save = pd.Series([np.random.randint(1, 81)])
    oList_save = pd.Series([np.random.randint(1, 81)])
    vList_save = pd.Series([np.random.randint(1, 81)])
    tList_save = pd.Series([np.random.randint(1, 81)])
    MdList_save = pd.Series([np.random.randint(1, 81)])
    MoList_save = pd.Series([np.random.randint(1, 81)])

    # 에피소드 데이터 추가
    reward_sheet.cell(row=1, column=i + 1, value=rlist_save.iloc[0])
    distance_sheet.cell(row=1, column=i + 1, value=dList_save.iloc[0])
    orientation_sheet.cell(row=1, column=i + 1, value=oList_save.iloc[0])
    velocity_sheet.cell(row=1, column=i + 1, value=vList_save.iloc[0])
    timestep_sheet.cell(row=1, column=i + 1, value=tList_save.iloc[0])
    max_distance_sheet.cell(row=1, column=i + 1, value=MdList_save.iloc[0])
    max_orientation_sheet.cell(row=1, column=i + 1, value=MoList_save.iloc[0])

    # 랜덤 에러 생성
    errors_per_episode = np.random.randint(1, 81)  # 각 에피소드당 생성할 에러 수 (최소 1, 최대 80)
    errors = random.sample([f"error_{j}" for j in range(1, 101)], errors_per_episode)  # 랜덤 에러 생성

    # 에러 데이터 추가
    new_row_index = error_sheet.max_row + 1
    for col, error in enumerate(errors, start=1):
        error_sheet.cell(row=new_row_index, column=col, value=error)

    # 랜덤 좌표 생성 및 저장
    x_coords = np.random.randint(0, 100, size=5)  # x 좌표 5개 생성
    y_coords = np.random.randint(0, 100, size=5)  # y 좌표 5개 생성

    # x_coor_snap 시트에 추가
    for col, x in enumerate(x_coords, start=1):
        x_coor_sheet.cell(row=new_row_index, column=col, value=x)

    # y_coor_snap 시트에 추가
    for col, y in enumerate(y_coords, start=1):
        y_coor_sheet.cell(row=new_row_index, column=col, value=y)

    i += 1  # 열 인덱스 증가

# 엑셀 파일 저장
workbook.save(file_path)
workbook.close()