import joblib
import pandas as pd
import sys

USD_TO_KRW = 1380

def load_model(path="medical_cost_model.joblib"):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        print("[오류] 학습된 모델 파일이 없습니다. 먼저 'python train.py'를 실행하세요.")
        sys.exit(1)

def get_user_profile():
    print("\n[사용자 건강 및 인구통계 정보 입력]")
    age = int(input("1. 나이 (예: 35): "))
    sex = input("2. 성별 (male / female): ").strip().lower()
    bmi = float(input("3. BMI 지수 (예: 24.5): "))
    children = int(input("4. 부양 자녀 수 (예: 1): "))
    smoker = input("5. 흡연 여부 (yes / no): ").strip().lower()
    region = input("6. 거주 지역 (southwest/southeast/northwest/northeast): ").strip().lower()
    return pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}])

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

# [기능 B] 건강 습관 개선 시 의료비 절감 시뮬레이션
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

def main():
    model = load_model()
    user_df = get_user_profile()
    feature_a_predict_cost(model, user_df)
    feature_b_simulate_savings(model, user_df)

if __name__ == "__main__":
    main()
    