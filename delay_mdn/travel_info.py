"""General travel information shown after the ranking. Display only: NOT part of the model or the evaluation.

All flights in BTS are U.S. domestic, so the documents section covers domestic travel. Rules change:
every tip points to the official source, and the report should say this text is general guidance.
Last checked: December 2026 (REAL ID enforcement since May 7, 2025; TSA 3-1-1 liquids rule still in effect).
"""
from __future__ import annotations

import datetime as dt

SNOW_AIRPORTS = {"BOS", "ORD", "MDW", "DEN", "MSP", "DTW", "EWR", "JFK", "LGA", "PHL", "CLE", "PIT", "SLC",
                 "BWI", "IAD", "DCA", "CMH", "IND", "MKE", "STL", "MCI", "BUF", "CVG", "ANC", "SEA", "PDX"}
THUNDERSTORM_AIRPORTS = {"MCO", "MIA", "FLL", "TPA", "RSW", "JAX", "ATL", "CLT", "IAH", "HOU", "DFW", "DAL",
                         "AUS", "SAT", "MSY", "BNA", "EWR", "JFK", "LGA", "PHL", "DCA", "IAD", "BWI", "ORD",
                         "MDW", "DEN", "PHX"}


def _busy_period(d: dt.date) -> str | None:
    if (d.month == 12 and d.day >= 18) or (d.month == 1 and d.day <= 4):
        return "end-of-year holidays"
    if d.month == 11 and 20 <= d.day <= 30:
        return "Thanksgiving week"
    if d.month == 7 and d.day <= 7:
        return "Independence Day week"
    return None


def travel_tips(origin: str, dest: str, date: dt.date, best_option: dict | None = None) -> list[str]:
    tips = []
    tips.append("Documents: this is a U.S. domestic trip, so U.S. citizens need no passport or visa. Adults need "
                "a REAL ID-compliant license or another TSA-accepted ID (a passport works) at security; TSA has "
                "enforced REAL ID since May 7, 2025. Non-U.S. citizens should carry their passport and the "
                "documents showing their immigration status. Accepted IDs: tsa.gov/travel/security-screening/identification")
    tips.append("Carry-on liquids: TSA's 3-1-1 rule still applies: containers of 3.4 oz (100 ml) or less, all in "
                "one quart-size bag per person. Larger bottles go in checked bags. Medications and baby formula are "
                "exceptions; declare them at screening. Some airports have CT-scanner lanes where liquids can stay "
                "in your bag: follow the officers' instructions. Details: tsa.gov")
    airports = {origin, dest}
    if date.month in (12, 1, 2, 3) and airports & SNOW_AIRPORTS:
        names = ", ".join(sorted(airports & SNOW_AIRPORTS))
        tips.append(f"Winter weather ({names}): snow and de-icing can delay departures. Pack medication, a charger "
                    "and a warm layer in your carry-on in case of a long wait, and check your airline's app the "
                    "evening before.")
    if date.month in (6, 7, 8) and airports & THUNDERSTORM_AIRPORTS:
        names = ", ".join(sorted(airports & THUNDERSTORM_AIRPORTS))
        tips.append(f"Summer thunderstorms ({names}): storms tend to build in the afternoon, so delays usually grow "
                    "through the day. Compare the morning and evening options in the ranking above.")
    busy = _busy_period(date)
    if busy:
        tips.append(f"Busy travel period ({busy}): expect long security lines and full flights, so rebooking after a "
                    "missed connection is harder. Arrive at the airport early.")
    if best_option and best_option.get("stops", 0) > 0 and best_option.get("p_miss", 0) >= 0.05:
        tips.append(f"Connection: the recommended trip has about a {best_option['p_miss']:.0%} chance of missing the "
                    "connection. Keep essentials in your carry-on, and know your airline's rebooking options.")
    tips.append("On the day: delays change hour by hour. Check your flight's status in the airline's app before "
                "leaving for the airport.")
    return tips