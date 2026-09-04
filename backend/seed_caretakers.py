"""
Seed the database with a diverse set of realistic caretaker profiles so the
matching page has real options to rank. Idempotent: skips caretakers whose
email already exists.

Run:  python -m backend.seed_caretakers
"""
from backend.database import SessionLocal, engine, Base
from backend.models import User, UserRole, CaretakerProfile
from backend.auth import hash_password

# Coordinates are around Hyderabad so distance ranking is meaningful.
CARETAKERS = [
    dict(email="priya.menon@care.com", full_name="Priya Menon", phone="9000000001",
         bio="Registered nurse specialising in dementia and post-stroke home care. "
             "Calm, patient, and experienced with wandering and sundowning.",
         years_experience=11, hourly_rate=450, daily_rate=3200, city="Hyderabad",
         latitude=17.4239, longitude=78.4483, max_travel_km=25,
         services_offered=["medication_management", "mobility_assistance", "meal_preparation",
                           "personal_hygiene", "companionship", "overnight_care"],
         services_refused=[], specializes_in_dementia=True,
         certifications=["Registered Nurse (RN)", "Dementia Care Certified"],
         average_rating=4.9, total_reviews=64),
    dict(email="arjun.rao@care.com", full_name="Arjun Rao", phone="9000000002",
         bio="Home health aide with strong experience in mobility support and "
             "daily-living assistance for elderly patients.",
         years_experience=6, hourly_rate=300, daily_rate=2200, city="Hyderabad",
         latitude=17.4483, longitude=78.3915, max_travel_km=20,
         services_offered=["mobility_assistance", "meal_preparation", "companionship",
                           "transport", "personal_hygiene"],
         services_refused=["overnight_care"], specializes_in_dementia=False,
         certifications=["Home Health Aide (HHA)"],
         average_rating=4.4, total_reviews=28),
    dict(email="fatima.sheikh@care.com", full_name="Fatima Sheikh", phone="9000000003",
         bio="Geriatric care specialist. 15 years with Alzheimer's patients, "
             "trained in behavioural management and family counselling.",
         years_experience=15, hourly_rate=550, daily_rate=4000, city="Secunderabad",
         latitude=17.4399, longitude=78.4983, max_travel_km=30,
         services_offered=["medication_management", "personal_hygiene", "companionship",
                           "overnight_care", "behavioural_management", "meal_preparation",
                           "mobility_assistance"],
         services_refused=[], specializes_in_dementia=True,
         certifications=["Geriatric Care Manager", "Dementia Care Certified", "CPR/First Aid"],
         average_rating=4.8, total_reviews=91),
    dict(email="john.dsouza@care.com", full_name="John D'Souza", phone="9000000004",
         bio="Companion caregiver focused on social engagement, light housekeeping "
             "and transport to appointments.",
         years_experience=3, hourly_rate=220, daily_rate=1600, city="Hyderabad",
         latitude=17.3850, longitude=78.4867, max_travel_km=15,
         services_offered=["companionship", "transport", "meal_preparation"],
         services_refused=["personal_hygiene", "overnight_care", "medication_management"],
         specializes_in_dementia=False, certifications=[],
         average_rating=4.1, total_reviews=12),
    dict(email="lakshmi.iyer@care.com", full_name="Lakshmi Iyer", phone="9000000005",
         bio="Palliative and dementia care nurse. Gentle approach for advanced-stage "
             "patients; experienced with feeding and hygiene support.",
         years_experience=9, hourly_rate=420, daily_rate=3000, city="Hyderabad",
         latitude=17.4126, longitude=78.4071, max_travel_km=22,
         services_offered=["medication_management", "personal_hygiene", "overnight_care",
                           "meal_preparation", "mobility_assistance", "companionship"],
         services_refused=[], specializes_in_dementia=True,
         certifications=["Registered Nurse (RN)", "Palliative Care"],
         average_rating=4.7, total_reviews=47),
    dict(email="sunita.patil@care.com", full_name="Sunita Patil", phone="9000000006",
         bio="Affordable day-time caregiver for independent seniors. Cooking, "
             "companionship and reminders.",
         years_experience=2, hourly_rate=180, daily_rate=1300, city="Hyderabad",
         latitude=17.4930, longitude=78.3910, max_travel_km=18,
         services_offered=["companionship", "meal_preparation", "medication_management"],
         services_refused=["overnight_care", "mobility_assistance"],
         specializes_in_dementia=False, certifications=["Basic Caregiving Course"],
         average_rating=4.0, total_reviews=7),
]


def main():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    created = 0
    for c in CARETAKERS:
        if db.query(User).filter(User.email == c["email"]).first():
            print(f"skip (exists): {c['email']}")
            continue
        user = User(
            email=c["email"], hashed_password=hash_password("password123"),
            role=UserRole.caretaker, full_name=c["full_name"], phone=c["phone"],
        )
        db.add(user); db.flush()
        prof = CaretakerProfile(
            user_id=user.id, bio=c["bio"], years_experience=c["years_experience"],
            hourly_rate=c["hourly_rate"], daily_rate=c["daily_rate"], available=True,
            city=c["city"], latitude=c["latitude"], longitude=c["longitude"],
            max_travel_km=c["max_travel_km"], services_offered=c["services_offered"],
            services_refused=c["services_refused"],
            specializes_in_dementia=c["specializes_in_dementia"],
            certifications=c["certifications"], average_rating=c["average_rating"],
            total_reviews=c["total_reviews"],
        )
        db.add(prof); created += 1
        print(f"created: {c['full_name']}")
    db.commit(); db.close()
    print(f"\nDone. {created} caretakers created. Login for any: <email> / password123")


if __name__ == "__main__":
    main()
