import pandas as pd
from openpyxl import load_workbook, Workbook
import random
import os
import numpy as np

# 엑셀 파일 경로
file_path = 'D:/ysg/240930_DQN_Transfer_J_result/1.xlsx'
new_sheet_name = 'Lateral_Errors'  # 새 시트 이름 설정

# 파일이 존재하는지 확인하고, 존재하지 않으면 새로 생성
if not os.path.exists(file_path):
    # 새 워크북 생성
    wb = Workbook()
    wb.save(file_path)

# 엑셀 파일 열기
workbook = load_workbook(file_path)

# 새로운 시트 생성 (이미 존재하면 무시)
if new_sheet_name not in workbook.sheetnames:
    workbook.create_sheet(title=new_sheet_name)

# 새로 생성한 시트 선택
sheet = workbook[new_sheet_name]

# 랜덤 에러 생성 함수
def generate_random_errors(num_errors):
    error_messages = [f"error_{i}" for i in range(1, 101)]  # 1부터 100까지의 에러 메시지
    return random.sample(error_messages, num_errors)  # 랜덤하게 선택

# 에피소드 수 정의
num_episodes = 100

# 각 에피소드에 대해 랜덤 에러 생성 후 추가
for episode in range(1, num_episodes + 1):
    errors_per_episode = np.random.randint(1, 81)  # 각 에피소드당 생성할 에러 수 (최소 1, 최대 80)

    # 랜덤 에러 생성
    errors = generate_random_errors(errors_per_episode)

    # 새 행 인덱스 계산 (기존 데이터의 최대 행을 기준으로)
    new_row_index = sheet.max_row+1

    # 새로운 데이터를 엑셀에 추가
    for col, error in enumerate(errors, start=1):  # 열은 1부터 시작
        sheet.cell(row=new_row_index, column=col, value=error)

# 엑셀 파일 저장
workbook.save(file_path)
workbook.close()