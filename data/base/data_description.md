# Dataset Description

This dataset is synthetic and anonymized. Teacher names are display labels only; no real personal data is included.

## Counts

| Entity | Count |
| :--- | ---: |
| Courses | 105 |
| Sections | 16 |
| Teachers | 36 |
| Rooms | 13 |
| Lecture rooms | 8 |
| Labs | 5 |
| Offerings | 105 |
| Student demands | 8 |

## Weekly geometry

- Teaching days: Mon, Tue, Wed, Thu, Fri
- Periods per day: 6
- Total weekly slots: 30
- Friday break slots (flat): [27]
- Friday break is hard: False
- Reserved blocks (flat): []

## Utilisation

| Metric | Value |
| :--- | ---: |
| Lecture demand (slots) | 225 |
| Lab demand (slots) | 60 |
| Lecture supply (slots) | 240 |
| Lab supply (slots) | 150 |
| Lecture utilisation | 93.8% |
| Lab utilisation | 40.0% |
| Overall utilisation | 73.1% |

## Files

| File | Contents |
| :--- | :--- |
| `config.json` | Slot structure, break windows and objective weights |
| `courses.csv` | Course catalogue, credit hours and session patterns |
| `sections.csv` | Student batches and sizes |
| `teachers.csv` | Anonymized faculty, rank, employment and load limits |
| `teacher_availability.csv` | Explicit blocked/preferred/avoid slots |
| `rooms.csv` | Lecture halls and labs with capacities |
| `offerings.csv` | Weekly course-section-teacher assignments |
| `student_demands.csv` | Optional soft-constraint requests (S10) |

## Schema

| File | Fields |
| :--- | :--- |
| `config.json` | `days`, `slots_per_day`, `slot_labels`, `friday_break_slots`, `friday_break_is_hard`, `reserved_blocks`, `weights`, `hard_weight` |
| `courses.csv` | `course_id`, `title`, `credit_hours`, `type`, `weekly_contact_slots`, `session_pattern`, `is_elective`, `elective_group` |
| `sections.csv` | `section_id`, `program`, `semester`, `size`, `home_building` |
| `teachers.csv` | `teacher_id`, `name`, `rank`, `employment`, `max_daily_slots`, `max_weekly_slots` |
| `teacher_availability.csv` | `teacher_id`, `day`, `slot`, `status` (`blocked`, `available`, `preferred`, `avoid`) |
| `rooms.csv` | `room_id`, `type`, `capacity`, `building`, `closed_slots` |
| `offerings.csv` | `offering_id`, `course_id`, `section_ids`, `teacher_id` |
| `student_demands.csv` | `demand_id`, `section_id`, `rule_type`, `target_day`, `weight` |

Semicolon-separated list fields (`section_ids`, `closed_slots`) use `;` as the separator.

## Notes

- Missing availability rows mean `available` by default.
- A shared elective is represented by one offering with several section ids; its audience is the sum of those section sizes.
- A 3-credit lab uses the session pattern `3`, which Spec 2 expands into one event of duration 3.
