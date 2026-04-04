'use client';

import { useEffect, useMemo, useState } from 'react';
import { useLocalStorage } from '@/lib/hooks/useLocalStorage';
import { STORAGE_KEYS } from '@/lib/storage';
import type { PayslipRecord, Transaction } from '@/types';
import { DEFAULT_CATEGORIES } from '@/lib/constants/categories';
import { formatCHF } from '@/lib/formatters';
import dynamic from 'next/dynamic';

const CsvExportButton = dynamic(
  () => import('@/components/ui/CsvIO').then((m) => m.CsvExportButton),
  { ssr: false }
);
import { CsvImportWithPreview } from '@/components/ui/CsvImportWithPreview';
import { Sparkline } from '@/components/dashboard/Sparkline';
import { SandDancePanel } from '@/components/charts/SandDancePanel';
import { transactionsToCsvRows } from '@/lib/utils/csv';
import { EXPENSES_GLOSSARY } from '@/lib/constants/expenses-glossary';
import {
  MONTH_KEYS,
  MONTH_LABELS,
  sumExpenses,
  toMonthly,
  type ExpenseBase,
  type ExpensesGlossary,
} from '@/lib/utils/expenses';
import { Plus, Trash2, Pencil, X, Home, Heart, Coffee, Car, Phone } from 'lucide-react';
import { buildPayslipIncomeByMonth } from '@/lib/utils/income-overlap';

const EMPTY_TX: Omit<Transaction, 'id'> = {
  date: new Date().toISOString().split('T')[0],
  type: 'expense',
  amount: 0,
  category: '',
  description: '',
  fundAllocation: undefined,
};

export default function SpendingPage() {
  const [transactions, setTransactions] = useLocalStorage<Transaction[]>(
    STORAGE_KEYS.transactions,
    []
  );
  const [payslips] = useLocalStorage<PayslipRecord[]>(STORAGE_KEYS.payslips, []);
  const defaultGlossary: ExpensesGlossary = {
    mode: 'monthly',
    base: {
      rent: EXPENSES_GLOSSARY.fixed.rent,
      healthInsurance: EXPENSES_GLOSSARY.fixed.healthInsurance,
      liability: EXPENSES_GLOSSARY.fixed.liability,
      food: EXPENSES_GLOSSARY.variable.food,
      transport: EXPENSES_GLOSSARY.variable.transport,
      mobile: EXPENSES_GLOSSARY.variable.mobile,
    },
    monthlyOverrides: {},
  };
  const [glossary, setGlossary] = useLocalStorage<ExpensesGlossary>(
    STORAGE_KEYS.expenses,
    defaultGlossary
  );
  const [presets, setPresets] = useLocalStorage<Record<string, ExpensesGlossary>>(
    STORAGE_KEYS.expensePresets,
    {}
  );
  const currentMonthKey = String(new Date().getMonth() + 1).padStart(2, '0');
  const [overrideMonth, setOverrideMonth] = useState(currentMonthKey);
  const [rangeStart, setRangeStart] = useState('01');
  const [rangeEnd, setRangeEnd] = useState('04');
  const [rangeField, setRangeField] = useState<keyof ExpenseBase>('rent');
  const [rangeValue, setRangeValue] = useState('');
  const [presetKey, setPresetKey] = useState('rent-690-1540');
  const [presetName, setPresetName] = useState('');
  const [presetRenameMap, setPresetRenameMap] = useState<Record<string, string>>({});
  const [showOverrideTools, setShowOverrideTools] = useState(false);
  const [showForm, setShowForm] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState(EMPTY_TX);
  const [filterMonth, setFilterMonth] = useState('');
  const [filterCategory, setFilterCategory] = useState('');
  const [filterType, setFilterType] = useState<'' | 'income' | 'expense'>('');
  const [search, setSearch] = useState('');
  const [includePayslips, setIncludePayslips] = useState(true);
  const [vizMode, setVizMode] = useState<'summary' | 'explore'>('summary');

  const payslipIncomeByMonth = useMemo(() => buildPayslipIncomeByMonth(payslips), [payslips]);
  const [focusMode] = useLocalStorage<boolean>(STORAGE_KEYS.focusMode, false);
  const [collapsedSections, setCollapsedSections] = useLocalStorage<Record<string, boolean>>(
    STORAGE_KEYS.focusExpenses,
    {}
  );

  const rows = useMemo(() => transactionsToCsvRows(transactions), [transactions]);

  const filtered = useMemo(() => {
    return transactions
      .filter((t) => !filterMonth || t.date.startsWith(filterMonth))
      .filter((t) => !filterCategory || t.category === filterCategory)
      .filter((t) => !filterType || t.type === filterType)
      .filter((t) => {
