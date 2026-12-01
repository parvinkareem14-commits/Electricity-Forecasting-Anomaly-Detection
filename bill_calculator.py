"""
Electricity Bill Calculation and Tariff Engine.
Provides configurable slab-based billing, period-over-period consumption analysis,
and cost estimation based on actual and forecasted electricity usage.
"""

import numpy as np
import pandas as pd


class ElectricityTariffEngine:
    """
    Configurable Electricity Tariff & Billing Engine.
    Supports tiered/slab pricing, fixed service charges, and regulatory taxes.
    """
    
    def __init__(
        self,
        currency="₹",
        fixed_charge=50.0,
        tax_percentage=5.0,
        slabs=None
    ):
        self.currency = currency
        self.fixed_charge = fixed_charge
        self.tax_percentage = tax_percentage
        
        # Default Tiered Tariff Slabs: (Limit in kWh, Rate per kWh)
        # E.g. 0-100 kWh @ ₹4.50, 101-300 kWh @ ₹6.50, 301-500 kWh @ ₹8.00, >500 kWh @ ₹9.50
        if slabs is None:
            self.slabs = [
                (100, 4.50),
                (300, 6.50),
                (500, 8.00),
                (float('inf'), 9.50)
            ]
        else:
            self.slabs = slabs

    def calculate_energy_charge(self, units_kwh):
        """
        Calculates energy charges based on consumption slabs.
        """
        if units_kwh <= 0:
            return 0.0, []

        total_energy_charge = 0.0
        remaining_units = units_kwh
        previous_limit = 0
        slab_breakdown = []

        for slab_limit, rate in self.slabs:
            slab_capacity = slab_limit - previous_limit
            units_in_slab = min(remaining_units, slab_capacity)
            
            if units_in_slab > 0:
                cost = units_in_slab * rate
                total_energy_charge += cost
                slab_breakdown.append({
                    'Slab_Range': f"{previous_limit + 1} - {slab_limit if slab_limit != float('inf') else 'Above'} kWh",
                    'Units': round(units_in_slab, 2),
                    'Rate': rate,
                    'Amount': round(cost, 2)
                })
                remaining_units -= units_in_slab
            else:
                break
                
            previous_limit = slab_limit

        return total_energy_charge, slab_breakdown

    def compute_total_bill(self, units_kwh):
        """
        Computes total bill breakdown including energy charges, fixed charges, and tax.
        """
        energy_charge, slab_breakdown = self.calculate_energy_charge(units_kwh)
        subtotal = energy_charge + self.fixed_charge
        tax_amount = (subtotal * self.tax_percentage) / 100.0
        total_bill = subtotal + tax_amount

        return {
            'Units_Consumed_kWh': round(units_kwh, 2),
            'Energy_Charge': round(energy_charge, 2),
            'Fixed_Charge': round(self.fixed_charge, 2),
            'Tax_Percentage': self.tax_percentage,
            'Tax_Amount': round(tax_amount, 2),
            'Total_Bill': round(total_bill, 2),
            'Currency': self.currency,
            'Slab_Breakdown': slab_breakdown
        }

    def compare_periods(self, current_units, previous_units):
        """
        Compares two billing cycles (Current vs Previous period) and calculates % changes.
        """
        curr_bill = self.compute_total_bill(current_units)
        prev_bill = self.compute_total_bill(previous_units)

        units_diff = current_units - previous_units
        units_pct_change = ((units_diff) / previous_units * 100.0) if previous_units > 0 else 0.0

        bill_diff = curr_bill['Total_Bill'] - prev_bill['Total_Bill']
        bill_pct_change = ((bill_diff) / prev_bill['Total_Bill'] * 100.0) if prev_bill['Total_Bill'] > 0 else 0.0

        if units_pct_change > 30:
            status = "⚠️ Significant Consumption Surge Detected"
        elif units_pct_change < -40:
            status = "⚠️ Unusually Sharp Drop in Consumption (Possible Inactivity or Disconnection)"
        elif units_pct_change > 10:
            status = "📈 Moderate Increase in Energy Usage"
        else:
            status = "🟢 Consumption Within Normal Expected Range"

        return {
            'Previous_Units_kWh': round(previous_units, 2),
            'Current_Units_kWh': round(current_units, 2),
            'Units_Difference_kWh': round(units_diff, 2),
            'Units_Percentage_Change': round(units_pct_change, 2),
            'Previous_Bill': prev_bill['Total_Bill'],
            'Current_Bill': curr_bill['Total_Bill'],
            'Bill_Difference': round(bill_diff, 2),
            'Bill_Percentage_Change': round(bill_pct_change, 2),
            'Currency': self.currency,
            'Status': status,
            'Current_Bill_Details': curr_bill,
            'Previous_Bill_Details': prev_bill
        }
