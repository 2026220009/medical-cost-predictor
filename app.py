import joblib
import pandas as pd
import sys

# 환율 가정 (1 USD = 1,380 KRW 기준 참고용 환산)
USD_TO_KRW = 1380


def load_model(path="medical_cost_model.joblib"):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        print("[오류] 학습된 모델 파일(medical_cost_model.joblib)이 없습니다.")
        print("먼저 'python train.py'를 실행하여 모델을 생성해 주세요.")
        sys.exit(1)


def get_user_profile():
    print("\n[사용자 건강 및 인구통계 정보 입력]")
    while True:
        try:
            age = int(input("1. 나이 (예: 35): "))
            if not (18 <= age <= 100):
                raise ValueError
            break
        except ValueError:
            print("  -> 18~100 사이의 정수를 입력해 주세요.")

    while True:
        sex = input("2. 성별 (male / female): ").strip().lower()
        if sex in ["male", "female"]:
            break
        print("  -> 'male' 또는 'female'로 입력해 주세요.")

    while True:
        try:
            bmi = float(input("3. BMI 지수 (예: 24.5): "))
            if not (10.0 <= bmi <= 60.0):
                raise ValueError
            break
        except ValueError:
            print("  -> 10.0~60.0 사이의 숫자를 입력해 주세요.")

    while True:
        try:
            children = int(input("4. 부양 자녀 수 (예: 1): "))
            if not (0 <= children <= 10):
                raise ValueError
            break
        except ValueError:
            print("  -> 0~10 사이의 정수를 입력해 주세요.")

    while True:
        smoker = input("5. 흡연 여부 (yes / no): ").strip().lower()
        if smoker in ["yes", "no"]:
            break
        print("  -> 'yes' 또는 'no'로 입력해 주세요.")

    regions = ["southwest", "southeast", "northwest", "northeast"]
    while True:
        region = input(f"6. 거주 지역 {regions}: ").strip().lower()
        if region in regions:
            break
        print(f"  -> {regions} 중 하나를 정확히 입력해 주세요.")

    return pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region,
            }
        ]
    )


# [기능 A] 개인 맞춤형 연간·월간 예상 의료비 계산
def feature_a_predict_cost(model, user_df):
    pred_usd = model.predict(user_df)[0]
    monthly_usd = pred_usd / 12
    pred_krw = pred_usd * USD_TO_KRW

    print("\n" + "=" * 55)
    print(" [기능 A] 개인 맞춤형 예상 의료비 분석 결과")
    print("=" * 55)
    print(f" - 예상 연간 의료비: ${pred_usd:,.2f} (약 {pred_krw:,.0f}원)")
    print(f" - 권장 월간 의료비 적립액: ${monthly_usd:,.2f} / 월")
    print("=" * 55)


# [기능 B] 건강 습관 개선(금연·정상 체중 달성) 시 의료비 절감 시뮬레이션
def feature_b_simulate_savings(model, user_df):
    current_usd = model.predict(user_df)[0]
    improved_df = user_df.copy()

    changes = []
    if improved_df.loc[0, "smoker"] == "yes":
        improved_df.loc[0, "smoker"] = "no"
        changes.append("금연 성공")
    if improved_df.loc[0, "bmi"] > 23.0:
        improved_df.loc[0, "bmi"] = 22.5
        changes.append("정상 BMI(22.5) 달성")

    print("\n" + "=" * 55)
    print(" [기능 B] 건강 생활습관 개선 시 의료비 절감 시뮬레이션")
    print("=" * 55)
    if not changes:
        print(" 현재 이미 비흡연자이며 적정 BMI(23.0 이하)를 유지하고 있습니다!")
        print(f" 유지 시 예상 연간 의료비: ${current_usd:,.2f}")
    else:
        improved_usd = model.predict(improved_df)[0]
        saved_usd = max(0.0, current_usd - improved_usd)
        saved_pct = (saved_usd / current_usd) * 100 if current_usd > 0 else 0
        print(f" - 시뮬레이션 조건: {', '.join(changes)}")
        print(f" - 현재 예상 연간 의료비  : ${current_usd:,.2f}")
        print(f" - 개선 후 예상 연간 의료비: ${improved_usd:,.2f}")
        print(f" -> 연간 예상 절감액: ${saved_usd:,.2f} ({saved_pct:.1f}% 절감)")
    print("=" * 55)


# [기능 C] 동일 연령대 평균 대비 의료비 위험도 등급 진단 및 권장 보험 플랜 안내
def feature_c_risk_diagnosis(model, user_df):
    pred_usd = model.predict(user_df)[0]
    age = user_df.loc[0, "age"]

    # 연령대별 기준 평균 의료비(데이터셋 통계 기반 기준선)
    if age < 30:
        benchmark = 9182.0
    elif age < 45:
        benchmark = 12490.0
    else:
        benchmark = 16750.0

    ratio = (pred_usd / benchmark) * 100

    if ratio < 85:
        grade = "양호 (Low Risk)"
        plan = "기본 실손 보장형 플랜 (자기부담금 상향으로 월 보험료 절약 권장)"
    elif ratio <= 125:
        grade = "보통 (Moderate Risk)"
        plan = "표준 종합 보장형 플랜 (일반 입원·통원 및 주요 질환 특약 균형 구성)"
    else:
        grade = "고위험 (High Risk)"
        plan = "집중 케어 보장형 플랜 (중대질환·입원 일당 강화 및 정기 건강검진 필수)"

    print("\n" + "=" * 55)
    print(" [기능 C] 연령대 대비 의료비 위험도 등급 및 보험 가이드")
    print("=" * 55)
    print(f" - 사용자 연령({age}세) 동년배 기준 평균 의료비: ${benchmark:,.2f}")
    print(f" - 사용자 예측 의료비 수준: 동년배 평균의 {ratio:.1f}%")
    print(f" - 의료비 위험도 등급: [{grade}]")
    print(f" - 맞춤형 권장 보험 플랜: {plan}")
    print("=" * 55)


def main():
    model = load_model()
    print("=======================================================")
    print("   개인 맞춤형 의료비 예측 및 건강 재무 코칭 시스템   ")
    print("=======================================================")
    user_df = get_user_profile()

    while True:
        print("\n[실행할 세부 기능을 선택하세요]")
        print(" 1. [기능 A] 개인 맞춤형 연간·월간 예상 의료비 계산")
        print(" 2. [기능 B] 건강 습관 개선 시 의료비 절감 시뮬레이션")
        print(" 3. [기능 C] 연령대 대비 의료비 위험도 진단 및 보험 가이드")
        print(" 4. 사용자 정보 다시 입력하기")
        print(" 0. 프로그램 종료")

        choice = input("선택 (0~4): ").strip()
        if choice == "1":
            feature_a_predict_cost(model, user_df)
        elif choice == "2":
            feature_b_simulate_savings(model, user_df)
        elif choice == "3":
            feature_c_risk_diagnosis(model, user_df)
        elif choice == "4":
            user_df = get_user_profile()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 메뉴 번호(0~4)를 입력해 주세요.")


if __name__ == "__main__":
    main()
    