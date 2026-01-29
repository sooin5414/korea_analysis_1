"""
주식 자동 분석 프로그램
5개 종목(ETN, PLTR, VRT, CCJ, TSLA) 매일 자동 분석
"""
import os
import sys

# SSL 인증서 문제 해결: 환경변수를 가장 먼저 설정
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import io
import schedule
import time
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# 환경 변수 로드
load_dotenv()

# 분석할 종목 리스트
TICKERS = ["ETN", "PLTR", "VRT", "CCJ", "TSLA"]

# Discord 설정
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")


class StockAnalyzer:
    """주식 분석 클래스"""

    def __init__(self, ticker: str):
        self.ticker = ticker
        self.data = None

    def fetch_data(self, period: str = "6mo") -> pd.DataFrame:
        """yfinance로 주가 데이터 수집"""
        try:
            # yfinance가 자체적으로 curl_cffi session을 처리하도록 함
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(period=period)

            if self.data.empty:
                print(f"[{self.ticker}] 데이터를 가져올 수 없습니다.")
                return None

            print(f"[{self.ticker}] 데이터 수집 성공: {len(self.data)}개 행")
            return self.data
        except Exception as e:
            print(f"[{self.ticker}] 데이터 수집 오류: {e}")
            return None

    def calculate_indicators(self) -> pd.DataFrame:
        """기술적 지표 계산 (RSI, MACD, 이동평균선)"""
        if self.data is None or self.data.empty:
            return None

        df = self.data.copy()

        # 이동평균선 (MA)
        df['MA5'] = df['Close'].rolling(window=5).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA60'] = df['Close'].rolling(window=60).mean()
        df['MA120'] = df['Close'].rolling(window=120).mean()

        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # MACD (Moving Average Convergence Divergence)
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        # 볼린저 밴드
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)

        self.data = df
        return df

    def analyze_buy_timing(self) -> dict:
        """매수 타이밍 분석 (조정 구간 감지)"""
        if self.data is None or self.data.empty:
            return None

        df = self.data.copy()
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest

        analysis = {
            'ticker': self.ticker,
            'current_price': latest['Close'],
            'date': df.index[-1].strftime('%Y-%m-%d'),
            'signals': [],
            'score': 0,  # -10 ~ +10 (음수: 매도, 양수: 매수)
            'recommendation': ''
        }

        # RSI 분석
        rsi = latest['RSI']
        analysis['rsi'] = rsi
        if rsi < 30:
            analysis['signals'].append(f"RSI {rsi:.1f} - 과매도 구간 (강한 매수 신호)")
            analysis['score'] += 3
        elif rsi < 40:
            analysis['signals'].append(f"RSI {rsi:.1f} - 조정 구간 (매수 고려)")
            analysis['score'] += 2
        elif rsi > 70:
            analysis['signals'].append(f"RSI {rsi:.1f} - 과매수 구간 (매도 고려)")
            analysis['score'] -= 2
        elif rsi > 80:
            analysis['signals'].append(f"RSI {rsi:.1f} - 강한 과매수 (매도 신호)")
            analysis['score'] -= 3
        else:
            analysis['signals'].append(f"RSI {rsi:.1f} - 중립 구간")

        # MACD 분석
        macd = latest['MACD']
        macd_signal = latest['MACD_Signal']
        macd_hist = latest['MACD_Hist']
        prev_macd_hist = prev['MACD_Hist']

        analysis['macd'] = macd
        analysis['macd_signal'] = macd_signal

        # MACD 골든크로스/데드크로스
        if prev_macd_hist < 0 and macd_hist > 0:
            analysis['signals'].append("MACD 골든크로스 발생 (매수 신호)")
            analysis['score'] += 2
        elif prev_macd_hist > 0 and macd_hist < 0:
            analysis['signals'].append("MACD 데드크로스 발생 (매도 신호)")
            analysis['score'] -= 2
        elif macd_hist > 0:
            analysis['signals'].append("MACD 양수 구간 (상승 추세)")
            analysis['score'] += 1
        else:
            analysis['signals'].append("MACD 음수 구간 (하락 추세)")
            analysis['score'] -= 1

        # 이동평균선 분석
        ma5 = latest['MA5']
        ma20 = latest['MA20']
        ma60 = latest['MA60'] if not pd.isna(latest['MA60']) else None

        # 정배열/역배열 체크
        if ma60 and ma5 > ma20 > ma60:
            analysis['signals'].append("이동평균선 정배열 (강세)")
            analysis['score'] += 2
        elif ma60 and ma5 < ma20 < ma60:
            analysis['signals'].append("이동평균선 역배열 (약세)")
            analysis['score'] -= 2

        # 가격이 이동평균선 아래로 이탈 (조정 구간)
        if latest['Close'] < ma20:
            pct_below = ((ma20 - latest['Close']) / ma20) * 100
            if pct_below > 10:
                analysis['signals'].append(f"20일선 대비 {pct_below:.1f}% 하락 (깊은 조정)")
                analysis['score'] += 2
            elif pct_below > 5:
                analysis['signals'].append(f"20일선 대비 {pct_below:.1f}% 하락 (조정 구간)")
                analysis['score'] += 1

        # 볼린저 밴드 분석
        bb_lower = latest['BB_Lower']
        bb_upper = latest['BB_Upper']

        if latest['Close'] <= bb_lower:
            analysis['signals'].append("볼린저 밴드 하단 이탈 (반등 가능성)")
            analysis['score'] += 2
        elif latest['Close'] >= bb_upper:
            analysis['signals'].append("볼린저 밴드 상단 이탈 (조정 가능성)")
            analysis['score'] -= 1

        # 최종 추천
        score = analysis['score']
        if score >= 5:
            analysis['recommendation'] = "강력 매수 추천"
        elif score >= 3:
            analysis['recommendation'] = "매수 고려"
        elif score >= 1:
            analysis['recommendation'] = "관망 (매수 우위)"
        elif score >= -1:
            analysis['recommendation'] = "중립"
        elif score >= -3:
            analysis['recommendation'] = "관망 (매도 우위)"
        else:
            analysis['recommendation'] = "매도 고려"

        return analysis

    def create_chart(self) -> io.BytesIO:
        """matplotlib로 차트 생성"""
        if self.data is None or self.data.empty:
            return None

        df = self.data.tail(90)  # 최근 90일

        # 한글 폰트 설정
        plt.rcParams['font.family'] = 'Malgun Gothic'
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(3, 1, figsize=(14, 10),
                                  gridspec_kw={'height_ratios': [3, 1, 1]})
        fig.suptitle(f'{self.ticker} 기술적 분석 차트', fontsize=16, fontweight='bold')

        # 1. 가격 차트 + 이동평균선 + 볼린저 밴드
        ax1 = axes[0]
        ax1.plot(df.index, df['Close'], label='종가', color='black', linewidth=1.5)
        ax1.plot(df.index, df['MA5'], label='MA5', color='red', linewidth=0.8, alpha=0.7)
        ax1.plot(df.index, df['MA20'], label='MA20', color='orange', linewidth=0.8, alpha=0.7)
        ax1.plot(df.index, df['MA60'], label='MA60', color='green', linewidth=0.8, alpha=0.7)

        # 볼린저 밴드
        ax1.fill_between(df.index, df['BB_Upper'], df['BB_Lower'],
                         alpha=0.1, color='blue', label='볼린저밴드')
        ax1.plot(df.index, df['BB_Upper'], color='blue', linewidth=0.5, linestyle='--')
        ax1.plot(df.index, df['BB_Lower'], color='blue', linewidth=0.5, linestyle='--')

        ax1.set_ylabel('가격 ($)')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_title('가격 & 이동평균선 & 볼린저밴드')

        # 2. RSI 차트
        ax2 = axes[1]
        ax2.plot(df.index, df['RSI'], label='RSI', color='purple', linewidth=1)
        ax2.axhline(y=70, color='red', linestyle='--', linewidth=0.8, label='과매수 (70)')
        ax2.axhline(y=30, color='green', linestyle='--', linewidth=0.8, label='과매도 (30)')
        ax2.axhline(y=50, color='gray', linestyle='-', linewidth=0.5)
        ax2.fill_between(df.index, df['RSI'], 50,
                         where=(df['RSI'] >= 50), alpha=0.3, color='red')
        ax2.fill_between(df.index, df['RSI'], 50,
                         where=(df['RSI'] < 50), alpha=0.3, color='green')
        ax2.set_ylabel('RSI')
        ax2.set_ylim(0, 100)
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_title('RSI (Relative Strength Index)')

        # 3. MACD 차트
        ax3 = axes[2]
        ax3.plot(df.index, df['MACD'], label='MACD', color='blue', linewidth=1)
        ax3.plot(df.index, df['MACD_Signal'], label='Signal', color='red', linewidth=1)
        colors = ['green' if val >= 0 else 'red' for val in df['MACD_Hist']]
        ax3.bar(df.index, df['MACD_Hist'], label='Histogram', color=colors, alpha=0.5)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_ylabel('MACD')
        ax3.legend(loc='upper left', fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_title('MACD (Moving Average Convergence Divergence)')

        # X축 날짜 포맷
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))

        plt.tight_layout()

        # 이미지를 바이트로 저장
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()

        return buf


class DiscordNotifier:
    """Discord 알림 클래스"""

    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    def send_message(self, message: str):
        """텍스트 메시지 전송"""
        try:
            import requests
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

            # HTML 태그를 Discord Markdown으로 변환
            message = message.replace('<b>', '**').replace('</b>', '**')
            message = message.replace('<code>', '`').replace('</code>', '`')

            payload = {
                "content": message
            }

            response = requests.post(
                self.webhook_url,
                json=payload,
                verify=False,
                timeout=10
            )

            if response.status_code == 204:  # Discord는 204 반환
                return True
            else:
                print(f"Discord 메시지 전송 실패: {response.status_code}")
                return False
        except Exception as e:
            print(f"Discord 메시지 전송 오류: {e}")
            return False

    def send_photo(self, photo: io.BytesIO, caption: str = ""):
        """차트 이미지 전송 (Discord는 파일 업로드 지원!)"""
        try:
            import requests
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

            photo.seek(0)

            files = {
                'file': (f'{caption}.png', photo, 'image/png')
            }

            payload = {
                "content": f"📊 {caption}"
            }

            response = requests.post(
                self.webhook_url,
                data=payload,
                files=files,
                verify=False,
                timeout=30
            )

            if response.status_code == 200 or response.status_code == 204:
                print(f"📊 Discord에 차트 전송 완료: {caption}")
                return True
            else:
                print(f"Discord 이미지 전송 실패: {response.status_code}")
                return False

        except Exception as e:
            print(f"Discord 이미지 전송 오류: {e}")
            return False


def format_analysis_message(analysis: dict) -> str:
    """분석 결과를 텔레그램 메시지 형식으로 변환"""
    if not analysis:
        return ""

    score = analysis['score']
    score_bar = ""
    if score > 0:
        score_bar = "🟢" * min(score, 5) + "⚪" * (5 - min(score, 5))
    elif score < 0:
        score_bar = "🔴" * min(abs(score), 5) + "⚪" * (5 - min(abs(score), 5))
    else:
        score_bar = "⚪⚪⚪⚪⚪"

    message = f"""
<b>📊 {analysis['ticker']} 분석 결과</b>
━━━━━━━━━━━━━━━━━━
📅 날짜: {analysis['date']}
💰 현재가: ${analysis['current_price']:.2f}

<b>📈 기술적 지표</b>
• RSI: {analysis['rsi']:.1f}
• MACD: {analysis['macd']:.3f}
• Signal: {analysis['macd_signal']:.3f}

<b>🔍 분석 신호</b>
"""
    for signal in analysis['signals']:
        message += f"• {signal}\n"

    message += f"""
<b>📊 종합 점수: {score}/10</b>
{score_bar}

<b>💡 추천: {analysis['recommendation']}</b>
━━━━━━━━━━━━━━━━━━
"""
    return message


def run_analysis():
    """전체 분석 실행"""
    print(f"\n{'='*50}")
    print(f"📊 주식 분석 시작 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}\n")

    # Discord 알림 설정
    notifier = None
    if DISCORD_WEBHOOK_URL:
        notifier = DiscordNotifier(DISCORD_WEBHOOK_URL)
        notifier.send_message(
            f"🚀 **주식 자동 분석 시작**\n"
            f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"📊 분석 종목: {', '.join(TICKERS)}"
        )

    all_analyses = []

    for ticker in TICKERS:
        print(f"\n--- {ticker} 분석 중 ---")

        # 분석 실행
        analyzer = StockAnalyzer(ticker)
        data = analyzer.fetch_data()

        if data is None:
            print(f"[{ticker}] 데이터 수집 실패")
            continue

        analyzer.calculate_indicators()
        analysis = analyzer.analyze_buy_timing()

        if analysis:
            all_analyses.append(analysis)

            # 콘솔 출력
            print(f"현재가: ${analysis['current_price']:.2f}")
            print(f"RSI: {analysis['rsi']:.1f}")
            print(f"점수: {analysis['score']}/10")
            print(f"추천: {analysis['recommendation']}")

            # Discord 전송
            if notifier:
                message = format_analysis_message(analysis)
                notifier.send_message(message)

                # 차트 생성 및 전송
                chart = analyzer.create_chart()
                if chart:
                    notifier.send_photo(
                        chart,
                        f"{ticker}_기술적_분석_차트"
                    )

    # 요약 메시지
    if notifier and all_analyses:
        summary = "\n**📋 종합 요약**\n━━━━━━━━━━━━━━━━━━\n"

        # 점수 기준 정렬
        sorted_analyses = sorted(all_analyses, key=lambda x: x['score'], reverse=True)

        for a in sorted_analyses:
            emoji = "🟢" if a['score'] >= 3 else "🟡" if a['score'] >= 0 else "🔴"
            summary += f"{emoji} **{a['ticker']}**: {a['score']}점 - {a['recommendation']}\n"

        # 매수 추천 종목
        buy_recommendations = [a for a in all_analyses if a['score'] >= 3]
        if buy_recommendations:
            summary += "\n**💡 매수 추천 종목**\n"
            for a in buy_recommendations:
                summary += f"• {a['ticker']} (${a['current_price']:.2f})\n"

        summary += f"\n⏰ 분석 완료: {datetime.now().strftime('%H:%M:%S')}"
        notifier.send_message(summary)

    print(f"\n{'='*50}")
    print(f"✅ 분석 완료 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}\n")


def scheduled_job():
    """스케줄된 작업 실행"""
    run_analysis()


def main():
    """메인 함수"""
    print("📊 주식 자동 분석 프로그램 시작")
    print(f"분석 종목: {', '.join(TICKERS)}")
    print("-" * 40)

    # Discord 설정 확인
    if not DISCORD_WEBHOOK_URL:
        print("⚠️ Discord 설정이 없습니다. .env 파일을 확인하세요.")
        print("   DISCORD_WEBHOOK_URL을 설정해주세요.")
        print("   Discord 알림 없이 콘솔 출력만 진행합니다.\n")
    else:
        print("✅ Discord 알림 설정 완료\n")

    # 즉시 1회 실행
    print("🔄 즉시 분석 실행...")
    scheduled_job()

    # 매일 오전 9시에 실행 (한국 시간 기준)
    schedule.every().day.at("09:00").do(scheduled_job)

    print("\n⏰ 스케줄러 시작 - 매일 09:00에 자동 실행됩니다.")
    print("   종료하려면 Ctrl+C를 누르세요.\n")

    try:
        while True:
            schedule.run_pending()
            time.sleep(60)  # 1분마다 체크
    except KeyboardInterrupt:
        print("\n\n👋 프로그램을 종료합니다.")


if __name__ == "__main__":
    main()
