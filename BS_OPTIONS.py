import argparse
import yfinance as yf
import pandas as pd
from math import log, sqrt, exp
from scipy.stats import norm

try:
    from rich import print
except ImportError:
    print = print  # fallback to normal print if rich not installed


def bs_price(S, K, r, T, sigma, option_type="call"):
    d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    if option_type.lower() == "call":
        price = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
    else:
        price = K * exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return price, d1, d2


def implied_vol(price, S, K, r, T, option_type="call", tol=1e-6, max_iter=100):
    low, high = 1e-6, 5.0
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mid_price, _, _ = bs_price(S, K, r, T, mid, option_type)
        if abs(mid_price - price) < tol:
            return mid
        if mid_price > price:
            high = mid
        else:
            low = mid
    return None


def calculate_greeks(S, K, r, T, sigma, option_type="call"):
    price, d1, d2 = bs_price(S, K, r, T, sigma, option_type)

    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)
    cdf_neg_d1 = norm.cdf(-d1)
    cdf_neg_d2 = norm.cdf(-d2)

    delta = cdf_d1 if option_type.lower() == "call" else cdf_d1 - 1
    gamma = pdf_d1 / (S * sigma * sqrt(T))
    vega = S * pdf_d1 * sqrt(T) / 100  # per 1% vol change
    if option_type.lower() == "call":
        theta = (- (S * pdf_d1 * sigma) / (2 * sqrt(T))
                 - r * K * exp(-r * T) * cdf_d2) / 365
        rho = K * T * exp(-r * T) * cdf_d2 / 100
    else:
        theta = (- (S * pdf_d1 * sigma) / (2 * sqrt(T))
                 + r * K * exp(-r * T) * cdf_neg_d2) / 365
        rho = -K * T * exp(-r * T) * cdf_neg_d2 / 100

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho
    }


def main():
    parser = argparse.ArgumentParser(description="Get option true price & implied vol")
    parser.add_argument("--ticker", help="Ticker symbol (e.g., AAPL)")
    parser.add_argument("--strike", type=float, help="Option strike price")
    parser.add_argument("--expiry", help="Option expiry date (YYYY-MM-DD)")
    parser.add_argument("--type", choices=["call", "put", "c", "p"], help="Option type")
    args = parser.parse_args()

    # Prompt ticker if missing
    if not args.ticker:
        args.ticker = input("Enter ticker symbol (e.g., AAPL): ").upper()

    ticker = yf.Ticker(args.ticker)

    # Get underlying price (scalar)
    underlying_price = float(ticker.history(period="1d")["Close"].iloc[-1])

    # Expiry selection
    if not args.expiry:
        expirations = ticker.options
        print("\n[bold cyan]Available expirations:[/bold cyan]")
        today = pd.Timestamp.today()
        for idx, date_str in enumerate(expirations, start=1):
            expiry_date = pd.to_datetime(date_str)
            days_left = (expiry_date - today).days
            print(f"[{idx}] {date_str} ({days_left} days)")

        while True:
            try:
                choice = int(input("Select expiry by number: "))
                if 1 <= choice <= len(expirations):
                    args.expiry = expirations[choice - 1]
                    break
                else:
                    print("[red]Invalid choice, try again.[/red]")
            except ValueError:
                print("[red]Please enter a valid number.[/red]")

    opt_chain = ticker.option_chain(args.expiry)

    # Option type handling
    if args.type in [None, "c", "p"]:
        args.type = input("Call or Put (c/p): ").strip().lower()
    if args.type == "c":
        args.type = "call"
    elif args.type == "p":
        args.type = "put"

    options_df = opt_chain.calls if args.type == "call" else opt_chain.puts

    # Strike selection
    if not args.strike:
        print(f"\n[bold cyan]Available strikes for {args.ticker}[/bold cyan] "
              f"(Underlying: [bold yellow]{underlying_price:.2f}[/bold yellow])")

        strikes = options_df["strike"].tolist()
        for idx, strike_val in enumerate(strikes, start=1):
            diff = strike_val - underlying_price
            pct_diff = (diff / underlying_price) * 100
            sign = "+" if diff > 0 else ""
            print(f"[{idx}] {strike_val:.2f} ({sign}{diff:.2f}, {sign}{pct_diff:.2f}%)")

        while True:
            try:
                choice = int(input("Select strike by number: "))
                if 1 <= choice <= len(strikes):
                    args.strike = strikes[choice - 1]
                    break
                else:
                    print("[red]Invalid choice, try again.[/red]")
            except ValueError:
                print("[red]Please enter a valid number.[/red]")

    # Calculate days to expiry, risk-free rate, etc
    days_to_expiry = (pd.to_datetime(args.expiry) - pd.Timestamp.today()).days
    T = days_to_expiry / 365.0
    r = 0.03  # fixed risk-free rate

    # Get option market price (scalar)
    row = options_df[options_df["strike"] == args.strike]
    if row.empty:
        print(f"[red]No option found for strike {args.strike}[/red]")
        print("Available strikes:", options_df["strike"].tolist())
        return

    market_price = float((row["bid"].iloc[0] + row["ask"].iloc[0]) / 2)

    # Calculate implied volatility
    iv = implied_vol(market_price, underlying_price, args.strike, r, T, args.type)
    if iv is None:
        print("[red]Could not calculate implied volatility[/red]")
        return

    # Calculate Black-Scholes theoretical price and Greeks
    true_price, _, _ = bs_price(underlying_price, args.strike, r, T, iv, args.type)
    greeks = calculate_greeks(underlying_price, args.strike, r, T, iv, args.type)

    # Output
    print("\n[bold green]--- OPTION PRICING RESULTS ---[/bold green]")
    print(f"[bold]Underlying:[/bold] {args.ticker} @ {underlying_price:.2f}")
    print(f"[bold]Option:[/bold] {args.strike} {args.type.upper()}, expiry {args.expiry}")
    print(f"[bold]Days to Expiry:[/bold] {days_to_expiry}")
    print(f"[bold]Market Price:[/bold] {market_price:.2f}")
    print(f"[bold]Implied Volatility:[/bold] {iv * 100:.2f}%")
    print(f"[bold]Black–Scholes Theoretical Price:[/bold] {true_price:.2f}")
    print(f"[bold]Delta:[/bold] {greeks['delta']:.4f}")
    print(f"[bold]Gamma:[/bold] {greeks['gamma']:.6f}")
    print(f"[bold]Vega:[/bold] {greeks['vega']:.4f}")
    print(f"[bold]Theta (per day):[/bold] {greeks['theta']:.4f}")
    print(f"[bold]Rho:[/bold] {greeks['rho']:.4f}")


if __name__ == "__main__":
    main()
