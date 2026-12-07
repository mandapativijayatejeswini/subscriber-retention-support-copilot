-- Q1: plan-level successful recharge totals, mean and unique subscribers
SELECT p.plan_name, SUM(r.amount_inr) AS revenue_inr, AVG(r.amount_inr) AS avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r INNER JOIN subscribers s ON r.subscriber_id=s.subscriber_id
INNER JOIN plans p ON s.plan_id=p.plan_id
WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2: subscribers with no successful recharge (LEFT JOIN preserves unmatched subscriber rows)
SELECT s.subscriber_id,s.tenure_months
FROM subscribers s LEFT JOIN (SELECT DISTINCT subscriber_id FROM recharges WHERE status='success') r
ON s.subscriber_id=r.subscriber_id WHERE r.subscriber_id IS NULL;

-- Q3: rank total successful recharge spend within city; ROW_NUMBER ties are broken by subscriber id
WITH totals AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) AS total
FROM subscribers s JOIN recharges r ON s.subscriber_id=r.subscriber_id
WHERE r.status='success' GROUP BY s.subscriber_id,s.city)
SELECT subscriber_id,city,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) AS rank,
DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) AS dense_rank,
ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) AS row_num
FROM totals ORDER BY city,total DESC,subscriber_id;

-- Q4: TP00010 chronological running successful recharge total
SELECT recharge_id,recharge_date,amount_inr,
SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) AS running_total
FROM recharges WHERE subscriber_id='TP00010' AND status='success'
ORDER BY recharge_date,recharge_id;
