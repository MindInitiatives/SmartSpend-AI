"""
src/data/source_synthetic.py
────────────────────────────
SmartSpend AI - generates synthetic training data for thin categories
using Faker and Nigerian merchant/narration templates.

Output: data/raw/source_synthetic.csv
"""

import os
import random
import pandas as pd
from faker import Faker

from src.config import RAW_DIR, THIN_CLASSES, SYNTHETIC_PER_CLASS, THIN_CLASS_COUNTS

fake = Faker("en_GB")
fake.seed_instance(42)
random.seed(42)


def _amt():
    return str(random.choice([200, 300, 500, 1000, 1500, 2000, 3000, 5000, 10000, 20000]))

def _phone():
    return f"{random.choice(['0803','0805','0806','0810','0813','0901','0903'])}{random.randint(1000000,9999999)}"


TEMPLATES: dict[str, list] = {
    # ── Charity: 30 templates × Faker names × wide randint → 9k+ unique strings ──
    "Charity": [
        lambda: f"donation to red cross {random.randint(500, 100_000)}",
        lambda: f"donation to lagos food bank {random.randint(500, 50_000)}",
        lambda: f"donation to give1project {random.randint(1_000, 80_000)}",
        lambda: f"donation to africaid {random.randint(500, 60_000)}",
        lambda: f"donation to oxfam {random.randint(500, 100_000)}",
        lambda: f"tithe payment rccg {random.randint(500, 50_000)}",
        lambda: f"tithe payment winners chapel {random.randint(500, 50_000)}",
        lambda: f"tithe payment mountain of fire {random.randint(500, 50_000)}",
        lambda: f"tithe payment deeper life {random.randint(500, 50_000)}",
        lambda: f"tithe payment living faith {random.randint(500, 50_000)}",
        lambda: f"church offering {fake.first_name().lower()} {fake.last_name().lower()} branch {random.randint(200, 20_000)}",
        lambda: f"zakat transfer {random.randint(1_000, 100_000)} ramadan",
        lambda: f"sadaqah mosque {random.randint(500, 50_000)}",
        lambda: f"sadaqah islamic centre {random.randint(500, 50_000)}",
        lambda: f"sadaqah {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 50_000)}",
        lambda: f"justgiving {fake.first_name().lower()} {fake.last_name().lower()} fundraiser {random.randint(1_000, 50_000)}",
        lambda: f"cancer research donation {random.randint(1_000, 50_000)}",
        lambda: f"flood relief donation {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"orphanage donation {fake.first_name().lower()} {random.randint(500, 30_000)}",
        lambda: f"charity donation {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 50_000)}",
        lambda: f"church tithe {fake.first_name().lower()} {fake.last_name().lower()} {random.choice(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])} {random.randint(500, 30_000)}",
        lambda: f"offering rccg {random.randint(200, 20_000)}",
        lambda: f"offering winners chapel {random.randint(200, 20_000)}",
        lambda: f"fundraiser {fake.first_name().lower()} {fake.last_name().lower()} cancer {random.randint(2_000, 100_000)}",
        lambda: f"fundraiser {fake.first_name().lower()} {fake.last_name().lower()} hospital {random.randint(5_000, 200_000)}",
        lambda: f"fundraiser {fake.first_name().lower()} {fake.last_name().lower()} school {random.randint(10_000, 500_000)}",
        lambda: f"islamic charity zakat {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"islamic charity sadaqah {fake.last_name().lower()} {random.randint(500, 50_000)}",
        lambda: f"cathedral offering {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(200, 30_000)}",
        lambda: f"food bank donation {fake.last_name().lower()} {random.randint(500, 50_000)}",
    ],
    "Allowance": [
        lambda: f"upkeep transfer {fake.first_name().lower()} {_phone()}",
        lambda: f"transfer {fake.first_name().lower()} monthly allowance",
        lambda: f"school fees {fake.last_name()} child",
        lambda: f"weekly upkeep {fake.first_name().lower()}",
        lambda: f"pocket money {fake.first_name().lower()}",
        lambda: f"children upkeep {random.choice(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])}",
        lambda: f"family allowance {fake.first_name().lower()}",
    ],
    # ── Gift: 30 templates × Faker names × wide randint → 9k+ unique strings ──
    "Gift": [
        lambda: f"jumia gift card {random.randint(500, 50_000)}",
        lambda: f"konga voucher online {random.randint(500, 30_000)}",
        lambda: f"amazon gift card purchase {random.randint(2_000, 50_000)}",
        lambda: f"gift voucher shoprite {random.randint(1_000, 30_000)}",
        lambda: f"gift voucher spar {random.randint(1_000, 20_000)}",
        lambda: f"gift voucher slot {random.randint(1_000, 30_000)}",
        lambda: f"gift voucher adidas {random.randint(2_000, 50_000)}",
        lambda: f"gift voucher zara {random.randint(5_000, 80_000)}",
        lambda: f"gift transfer {fake.first_name().lower()} {fake.last_name().lower()} birthday {random.randint(1_000, 50_000)}",
        lambda: f"christmas gift shoprite {random.randint(2_000, 50_000)}",
        lambda: f"christmas gift slot {random.randint(1_000, 30_000)}",
        lambda: f"christmas gift adidas {random.randint(3_000, 60_000)}",
        lambda: f"eid gift card jumia {random.randint(500, 30_000)}",
        lambda: f"eid gift card konga {random.randint(500, 20_000)}",
        lambda: f"birthday gift {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"gift {fake.first_name().lower()} {fake.last_name().lower()} birthday {random.randint(1_000, 50_000)}",
        lambda: f"gift {fake.first_name().lower()} {fake.last_name().lower()} wedding {random.randint(5_000, 200_000)}",
        lambda: f"gift {fake.first_name().lower()} {fake.last_name().lower()} graduation {random.randint(5_000, 100_000)}",
        lambda: f"voucher purchase jumia {random.randint(1_000, 25_000)}",
        lambda: f"voucher purchase konga {random.randint(1_000, 20_000)}",
        lambda: f"graduation gift {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(5_000, 100_000)}",
        lambda: f"valentine gift card jumia {random.randint(500, 20_000)}",
        lambda: f"valentine gift card konga {random.randint(500, 15_000)}",
        lambda: f"anniversary gift {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(5_000, 150_000)}",
        lambda: f"e-gift card amazon {random.randint(2_000, 50_000)}",
        lambda: f"e-gift card netflix {random.randint(2_000, 20_000)}",
        lambda: f"e-gift card steam {random.randint(2_000, 30_000)}",
        lambda: f"wedding gift {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(10_000, 300_000)}",
        lambda: f"gift card purchase shoprite {random.randint(1_000, 50_000)}",
        lambda: f"present {fake.first_name().lower()} {fake.last_name().lower()} {random.choice(['birthday','christmas','eid','graduation'])} {random.randint(1_000, 80_000)}",
    ],
    "Subscription": [
        lambda: f"netflix {random.choice(['monthly','standard','premium'])} plan",
        lambda: f"showmax {random.choice(['monthly','annual'])} plan",
        lambda: f"spotify premium {_amt()}",
        lambda: f"apple music subscription {_amt()}",
        lambda: f"boomplay music {random.choice(['monthly','annual'])}",
        lambda: f"audiomack premium {_amt()}",
        lambda: f"iroko tv {random.choice(['monthly','annual'])} plan",
        lambda: f"youtube premium monthly",
        lambda: f"amazon prime video {_amt()}",
        lambda: f"canva pro subscription {_amt()}",
        lambda: f"microsoft 365 {random.choice(['personal','family'])} plan",
        lambda: f"chatgpt plus monthly subscription",
    ],
    "Entertainment": [
        lambda: f"genesis cinemas {random.choice(['lekki','maryland','palms'])}",
        lambda: f"silverbird cinemas {random.choice(['vi','galleria','abuja'])} {_amt()}",
        lambda: f"filmhouse imax {random.choice(['maryland','lekki'])}",
        lambda: f"terra kulture victoria island",
        lambda: f"steam game purchase {_amt()}",
        lambda: f"playstation store {random.choice(['ps4','ps5'])} game",
        lambda: f"xbox game pass {random.choice(['monthly','annual'])}",
        lambda: f"event ticket {fake.city()} {_amt()}",
        lambda: f"concert ticket {fake.last_name()} show",
    ],
    "Health": [
        lambda: f"healthplus pharmacy {random.choice(['lekki','vi','ikeja','abuja'])}",
        lambda: f"medplus {random.choice(['maryland','festac','surulere'])}",
        lambda: f"alpha pharma {fake.city().lower()} {_amt()}",
        lambda: f"hygeia hmo {random.choice(['monthly','annual'])} premium",
        lambda: f"reliance hmo premium {_amt()}",
        lambda: f"reddington hospital {random.choice(['consultation','lab test'])}",
        lambda: f"lagoon hospital {random.choice(['vi','apapa','ikeja'])}",
        lambda: f"drugstoc pharmacy {_amt()}",
        lambda: f"nhis contribution {_amt()}",
    ],
    "Airtime": [
        lambda: f"mtn airtime {random.choice(['200','500','1000','1500'])}",
        lambda: f"airtel data bundle {random.choice(['1gb','2gb','5gb','10gb'])}",
        lambda: f"glo data {random.choice(['weekly','monthly'])} {_amt()}",
        lambda: f"9mobile recharge {random.choice(['200','500','1000'])}",
        lambda: f"mtn recharge card {_amt()}",
        lambda: f"smile internet monthly {_amt()}",
        lambda: f"spectranet monthly data {_amt()}",
        lambda: f"ipnx internet {random.choice(['monthly','annual'])} {_amt()}",
    ],
    # ── Bills: utility providers × amounts × IDs → 9k+ unique strings ────────
    "Bills": [
        lambda: f"ekedc prepaid token {random.randint(1_000, 100_000)}",
        lambda: f"ekedc electricity {random.choice(['prepaid','postpaid'])} {random.randint(1_000, 100_000)}",
        lambda: f"ekedc meter {random.randint(10_000_000, 99_999_999)} {random.randint(1_000, 100_000)}",
        lambda: f"ekedc vend {random.randint(1_000, 100_000)}",
        lambda: f"ikedc prepaid token {random.randint(1_000, 100_000)}",
        lambda: f"ikedc electricity unit {random.randint(1_000, 100_000)}",
        lambda: f"ikedc meter {random.randint(10_000_000, 99_999_999)} {random.randint(1_000, 100_000)}",
        lambda: f"aedc prepaid {random.randint(1_000, 100_000)}",
        lambda: f"aedc electricity token {random.randint(1_000, 100_000)}",
        lambda: f"phedc electricity token {random.randint(1_000, 100_000)}",
        lambda: f"phedc prepaid token {random.randint(1_000, 100_000)}",
        lambda: f"eedc prepaid meter {random.randint(1_000, 100_000)}",
        lambda: f"eedc electricity bill {random.randint(1_000, 100_000)}",
        lambda: f"dstv {random.choice(['compact','premium','confam','yanga','access','padi'])} subscription {random.randint(2_500, 24_500)}",
        lambda: f"dstv renewal {fake.last_name().lower()} {random.randint(2_500, 24_500)}",
        lambda: f"dstv smartcard {random.randint(10_000_000, 99_999_999)} {random.randint(2_500, 24_500)}",
        lambda: f"gotv {random.choice(['jolli','max','lite','supa','smallie','value'])} plan {random.randint(1_200, 7_200)}",
        lambda: f"gotv renewal {fake.last_name().lower()} {random.randint(1_200, 7_200)}",
        lambda: f"gotv decoder {random.randint(10_000_000, 99_999_999)} {random.randint(1_200, 7_200)}",
        lambda: f"startimes {random.choice(['nova','basic','smart','super','chinese'])} plan {random.randint(900, 5_000)}",
        lambda: f"startimes renewal {fake.last_name().lower()} {random.randint(900, 5_000)}",
        lambda: f"multichoice {random.choice(['dstv','gotv'])} {fake.last_name().lower()} {random.randint(1_200, 24_500)}",
        lambda: f"cable tv {random.choice(['dstv','gotv','startimes'])} {fake.last_name().lower()} {random.randint(900, 24_500)}",
        lambda: f"lawma waste levy {random.choice(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])} {random.randint(3_000, 30_000)}",
        lambda: f"water bill {fake.city().lower()} {random.randint(1_000, 20_000)}",
        lambda: f"electricity bill {fake.city().lower()} {random.randint(2_000, 100_000)}",
        lambda: f"prepaid electricity {fake.city().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"electricity token purchase {fake.city().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"phcn bill payment {fake.last_name().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"utility payment {random.choice(['ekedc','ikedc','aedc','phedc','eedc'])} {random.randint(1_000, 100_000)}",
    ],
    # ── Transport: fuel stations × ride-hailing × cities → 9k+ unique strings ─
    "Transport": [
        lambda: f"nnpc fuel {random.choice(['petrol','diesel'])} {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"nnpc petrol station {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"oando filling station {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"oando petrol {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"total petrol {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"total filling station {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"mobil fuel station {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"conoil petrol {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"fuel purchase {random.choice(['nnpc','oando','total','mobil','conoil'])} {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"petrol purchase {fake.city().lower()} {random.randint(3_000, 50_000)}",
        lambda: f"diesel purchase {fake.city().lower()} {random.randint(10_000, 200_000)}",
        lambda: f"uber trip {fake.city().lower()} {random.randint(500, 8_000)}",
        lambda: f"uber ride {fake.city().lower()} {random.randint(500, 8_000)}",
        lambda: f"bolt ride {fake.city().lower()} {random.randint(400, 7_000)}",
        lambda: f"bolt trip {fake.city().lower()} {random.randint(400, 7_000)}",
        lambda: f"indriver ride {fake.city().lower()} {random.randint(400, 6_000)}",
        lambda: f"gigm bus ticket {fake.city().lower()} {random.randint(2_500, 15_000)}",
        lambda: f"abc transport {fake.city().lower()} {random.randint(2_500, 12_000)}",
        lambda: f"peace mass transit {fake.city().lower()} {random.randint(2_000, 10_000)}",
        lambda: f"god is good motors {fake.city().lower()} {random.randint(2_000, 12_000)}",
        lambda: f"bus fare {fake.city().lower()} {random.randint(200, 2_000)}",
        lambda: f"transport fare {fake.city().lower()} {random.randint(200, 5_000)}",
        lambda: f"flight ticket {fake.city().lower()} {random.randint(15_000, 200_000)}",
        lambda: f"flight {random.choice(['arik','air peace','dana','azman','ibom air'])} {fake.city().lower()} {random.randint(15_000, 200_000)}",
        lambda: f"parking fee {fake.city().lower()} {random.randint(200, 5_000)}",
        lambda: f"toll gate payment {fake.city().lower()} {random.randint(200, 2_000)}",
        lambda: f"keke napep {fake.city().lower()} {random.randint(100, 1_000)}",
        lambda: f"danfo bus {fake.city().lower()} {random.randint(100, 800)}",
        lambda: f"rideshare {random.choice(['uber','bolt','indriver'])} {fake.city().lower()} {random.randint(400, 8_000)}",
        lambda: f"vehicle fuel {random.choice(['nnpc','oando','total','mobil'])} {fake.last_name().lower()} {random.randint(5_000, 100_000)}",
    ],
    # ── Groceries: supermarkets × cities × amounts → 9k+ unique strings ───────
    "Groceries": [
        lambda: f"shoprite {random.choice(['palms lekki','ikeja city mall','festac','wuse abuja','victoria island','lugbe'])} {random.randint(2_000, 80_000)}",
        lambda: f"shoprite supermarket {fake.city().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"shoprite groceries {fake.last_name().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"spar supermarket {fake.city().lower()} {random.randint(1_500, 60_000)}",
        lambda: f"spar {random.choice(['lekki','apapa','abuja','ph','ibadan','owerri'])} {random.randint(1_500, 60_000)}",
        lambda: f"spar weekly groceries {fake.city().lower()} {random.randint(3_000, 60_000)}",
        lambda: f"ebeano supermarket {random.choice(['lekki','victoria island','ikeja','garki'])} {random.randint(3_000, 70_000)}",
        lambda: f"ebeano weekly shop {fake.city().lower()} {random.randint(3_000, 70_000)}",
        lambda: f"grand square {fake.city().lower()} {random.randint(2_000, 50_000)}",
        lambda: f"grand square supermarket {fake.city().lower()} {random.randint(2_000, 50_000)}",
        lambda: f"hubmart {random.choice(['lekki','magodo','gbagada','sangotedo'])} {random.randint(3_000, 60_000)}",
        lambda: f"hubmart supermarket {fake.city().lower()} {random.randint(3_000, 60_000)}",
        lambda: f"justrite supermarket {random.choice(['ibadan','abeokuta','ijebu','ogbomosho'])} {random.randint(1_000, 40_000)}",
        lambda: f"bestbuy mart {fake.city().lower()} {random.randint(1_000, 40_000)}",
        lambda: f"market purchase {fake.city().lower()} {random.randint(500, 30_000)}",
        lambda: f"grocery {fake.last_name().lower()} {fake.city().lower()} {random.randint(500, 30_000)}",
        lambda: f"supermarket purchase {fake.city().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"daily groceries {fake.city().lower()} {random.randint(500, 20_000)}",
        lambda: f"food items purchase {fake.city().lower()} {random.randint(1_000, 50_000)}",
        lambda: f"foodstuff purchase {fake.city().lower()} {random.randint(1_000, 50_000)}",
        lambda: f"grocery shopping {fake.last_name().lower()} {random.randint(1_000, 80_000)}",
        lambda: f"bulk groceries {fake.city().lower()} {random.randint(10_000, 200_000)}",
        lambda: f"fresh produce {fake.city().lower()} market {random.randint(500, 20_000)}",
        lambda: f"provision store {fake.city().lower()} {random.randint(500, 15_000)}",
        lambda: f"grocery delivery {random.choice(['chowdeck','market square','mkobo'])} {fake.city().lower()} {random.randint(1_500, 30_000)}",
        lambda: f"warehouse groceries {fake.city().lower()} {random.randint(5_000, 150_000)}",
        lambda: f"shoprite purchase {fake.city().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"spar purchase {fake.city().lower()} {random.randint(1_500, 60_000)}",
        lambda: f"superstore {random.choice(['shoprite','spar','ebeano','grand square','hubmart'])} {fake.city().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"grocery mart {fake.last_name().lower()} {fake.city().lower()} {random.randint(1_000, 60_000)}",
    ],
    # ── Services: e-commerce, fintechs, professional services → 9k+ unique ────
    "Services": [
        lambda: f"konga {random.choice(['purchase','order','checkout','delivery'])} {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"konga online {fake.city().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"jumia {random.choice(['order','delivery','purchase','express'])} {fake.last_name().lower()} {random.randint(1_000, 80_000)}",
        lambda: f"jumia mart {fake.city().lower()} {random.randint(1_000, 80_000)}",
        lambda: f"slot gadgets {random.choice(['ikeja','vi','abuja','ph','ibadan'])} {random.randint(5_000, 500_000)}",
        lambda: f"slot electronics {fake.city().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"yudala {random.choice(['laptop','phone','tv','electronics','tablet'])} {fake.city().lower()} {random.randint(10_000, 500_000)}",
        lambda: f"opay {random.choice(['transfer','payment','bill payment','pos'])} {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"opay pos merchant {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"palmpay transfer {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"palmpay merchant {fake.city().lower()} {random.randint(500, 100_000)}",
        lambda: f"kuda {random.choice(['transfer','payment','withdrawal'])} {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"moniepoint pos {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"moniepoint transfer {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"flutterwave payment {fake.last_name().lower()} {random.randint(1_000, 500_000)}",
        lambda: f"paystack checkout {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"interswitch pos {fake.city().lower()} {random.randint(500, 200_000)}",
        lambda: f"quickteller {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"home service {fake.last_name().lower()} {fake.city().lower()} {random.randint(2_000, 50_000)}",
        lambda: f"professional service {fake.last_name().lower()} {random.randint(5_000, 300_000)}",
        lambda: f"repair service {fake.city().lower()} {random.randint(2_000, 80_000)}",
        lambda: f"laundry service {fake.last_name().lower()} {fake.city().lower()} {random.randint(1_000, 20_000)}",
        lambda: f"cleaning service {fake.last_name().lower()} {random.randint(2_000, 30_000)}",
        lambda: f"delivery service {fake.city().lower()} {random.randint(500, 10_000)}",
        lambda: f"printing service {fake.last_name().lower()} {fake.city().lower()} {random.randint(500, 20_000)}",
        lambda: f"salon service {fake.last_name().lower()} {fake.city().lower()} {random.randint(1_000, 50_000)}",
        lambda: f"e-commerce {random.choice(['konga','jumia','jiji'])} {fake.last_name().lower()} {random.randint(1_000, 150_000)}",
        lambda: f"pos payment {fake.last_name().lower()} {fake.city().lower()} {random.randint(500, 200_000)}",
        lambda: f"web purchase {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"online service {fake.last_name().lower()} {fake.city().lower()} {random.randint(1_000, 50_000)}",
    ],
    # ── Others: sundry transfers, bank charges, ATM, misc → 9k+ unique ────────
    "Others": [
        lambda: f"branch loan repayment {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"branch loan disbursement {fake.last_name().lower()} {random.randint(5_000, 200_000)}",
        lambda: f"branch transfer {fake.last_name().lower()} {random.randint(1_000, 200_000)}",
        lambda: f"sterling bank transfer {fake.last_name().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"wema bank transfer {fake.last_name().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"standard chartered {fake.last_name().lower()} {random.randint(10_000, 1_000_000)}",
        lambda: f"gtb transfer {fake.last_name().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"access bank {fake.last_name().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"miscellaneous payment {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"sundry transfer {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"sundry payment {fake.last_name().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"inter bank transfer {fake.last_name().lower()} {random.randint(5_000, 1_000_000)}",
        lambda: f"nip transfer {fake.last_name().lower()} {random.randint(5_000, 1_000_000)}",
        lambda: f"atm withdrawal {fake.city().lower()} {random.randint(1_000, 100_000)}",
        lambda: f"cash withdrawal {fake.city().lower()} {random.randint(1_000, 500_000)}",
        lambda: f"teller withdrawal {fake.city().lower()} {random.randint(5_000, 500_000)}",
        lambda: f"reversal {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"refund {fake.last_name().lower()} {random.randint(500, 100_000)}",
        lambda: f"service charge {fake.last_name().lower()} {random.randint(100, 5_000)}",
        lambda: f"bank charge {random.choice(['maintenance','sms','card','monthly'])} {random.randint(10, 5_000)}",
        lambda: f"stamp duty {fake.last_name().lower()} {random.randint(50, 500)}",
        lambda: f"inflow {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 1_000_000)}",
        lambda: f"outflow {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 500_000)}",
        lambda: f"payment {fake.first_name().lower()} {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"credit alert {fake.last_name().lower()} {random.randint(1_000, 1_000_000)}",
        lambda: f"debit alert {fake.last_name().lower()} {random.randint(1_000, 500_000)}",
        lambda: f"transfer receipt {fake.last_name().lower()} {random.randint(1_000, 500_000)}",
        lambda: f"pos reversal {fake.last_name().lower()} {random.randint(500, 50_000)}",
        lambda: f"unclassified debit {fake.last_name().lower()} {random.randint(500, 200_000)}",
        lambda: f"unknown transaction {fake.last_name().lower()} {random.randint(500, 100_000)}",
    ],
}


def load() -> pd.DataFrame:
    rows = []
    for label in THIN_CLASSES:
        templates = TEMPLATES.get(label, [])
        if not templates:
            print(f"    {label}: no templates defined - skipping")
            continue
        count = THIN_CLASS_COUNTS.get(label, SYNTHETIC_PER_CLASS)
        batch = [{"text": random.choice(templates)(), "label": label}
                 for _ in range(count)]
        rows.extend(batch)
        print(f"    {label:<16} {len(batch):,} rows (target {count:,})")

    df = pd.DataFrame(rows)
    df["text"] = df["text"].str.lower().str.strip()
    print(f"\n  Total synthetic: {len(df):,} rows")
    return df


def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    df = load()
    df.to_csv(os.path.join(RAW_DIR, "source_synthetic.csv"), index=False)
    print(f"\n  Saved -> data/raw/source_synthetic.csv")


if __name__ == "__main__":
    run()
