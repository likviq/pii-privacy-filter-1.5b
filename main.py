import time

from app.services.openai_privacy_filter_service import OpenAIPrivacyFilterService


short_pii_text = "My name is Sarah and I live in London"
long_pii_text = """
Subject: New Position Available – Senior Clinical Research Coordinator, MelbourneDear Dr. James Whitfield,I hope this message finds you well. My name is Rebecca Hartley, and I am reaching out on behalf of the Recruitment Division at the Royal Melbourne Institute of Clinical Research (RMIC). We obtained your contact through the Australian Medical Association's professional directory, and we believe your profile aligns exceptionally well with an exciting new opportunity we are currently filling.Before I elaborate on the role, please allow me to confirm your contact details for our records. We have you listed at j.whitfield@clinicalresearch.net.au, residing at 47 Banksia Grove, Hawthorn VIC 3122. Your registered mobile number is +61 412 887 334, and your Medicare Provider Number is 2847361B. If any of these details are incorrect, please let us know immediately so we can update our files.Position: Senior Clinical Research Coordinator
Location: Royal Melbourne Institute of Clinical Research, 220 Flemington Road, Parkville VIC 3052
Division: Oncology & Immunotherapy Trials Unit
Contract Type: Full-time, permanent
Salary Range: AUD $145,000 – $165,000 per annum + superannuation
Closing Date: 30 June 2026About the RoleThe Royal Melbourne Institute of Clinical Research is one of Australia's premier academic medical centres, conducting Phase I through Phase IV clinical trials across oncology, cardiology, neurology, and infectious disease. We are currently seeking an experienced Senior Clinical Research Coordinator to lead our expanding Oncology & Immunotherapy Trials Unit.The successful candidate will be responsible for overseeing the day-to-day operations of multiple concurrent clinical trials, ensuring full compliance with Good Clinical Practice (GCP) guidelines, the Australian Clinical Trials Handbook, and relevant TGA (Therapeutic Goods Administration) regulations. You will serve as the primary liaison between principal investigators, sponsor companies, ethics committees, and trial participants.This is a rare opportunity to join a team at the forefront of immunotherapy research, including CAR-T cell therapy trials, checkpoint inhibitor studies, and novel mRNA vaccine development programs currently under Phase II evaluation.Key ResponsibilitiesThe Senior Clinical Research Coordinator will be expected to manage all aspects of trial coordination from site initiation through closeout. This includes, but is not limited to, protocol development review, patient recruitment, informed consent procedures, adverse event reporting, data entry into electronic data capture (EDC) systems, and preparation of regulatory submissions to the Human Research Ethics Committee (HREC).You will work closely with our lead Principal Investigator, Professor Anita Kaur Sandhu (MBBS, PhD, FRACP), whose team has successfully completed 14 Phase III oncology trials in the past eight years. Professor Sandhu is particularly well known for her groundbreaking work in HER2-positive breast cancer immunotherapy published in The Lancet Oncology in 2023.The role also requires proficiency in managing electronic patient records using MedicalDirector Clinical and Best Practice software. Familiarity with REDCap and CTMS platforms is considered highly desirable.About YouWe are looking for a candidate with a minimum of five years of experience in clinical research coordination, ideally within an oncology or immunotherapy setting. The ideal candidate will hold a Bachelor's degree or higher in a health-related discipline, and certification through the Society of Clinical Research Associates (SoCRA) or the Association of Clinical Research Professionals (ACRP) will be highly regarded.You should be a confident communicator who can work autonomously while managing multiple stakeholders simultaneously. Experience with patient-facing roles is essential, as is a demonstrated ability to manage sensitive participant data in full compliance with the Australian Privacy Act 1988 (Cth) and the NHMRC National Statement on Ethical Conduct in Human Research.The successful applicant must hold a valid Working with Vulnerable People (WWP) check and be up to date with all vaccinations as required under Victorian health worker immunisation obligations, including annual influenza and COVID-19 boosters.
"""

def main():
    openai_privacy_filter = OpenAIPrivacyFilterService()

    pii_text = long_pii_text
    print("%" * 30, f"PII text {pii_text}")

    start_time = time.time()
    result = openai_privacy_filter.run_api(
        pii_text=pii_text
    )
    print(f"API Filtering results: {result}. Processing time - {time.time() - start_time}")

    print("=" * 30)

    start_time = time.time()
    result = openai_privacy_filter.run_model(
        pii_text=pii_text
    )
    print(f"Model Filtering results: {result}. Processing time - {time.time() - start_time}")

    print("=" * 30)

    start_time = time.time()
    result = openai_privacy_filter.redact_text(
        pii_text=pii_text
    )
    print(f"Model Filtering results: {result}. Processing time - {time.time() - start_time}")

if __name__ == "__main__":
    main()
